"""两个独立目标：Variance 规划发声条件，Acoustic 在给定条件下学习音色与吐字。"""
from __future__ import annotations

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from basics.controls import CATEGORIES, CONTROL_DIM, STATE_DIM, neutral_state_values
from basics.masking import acoustic_supervision_mask
from modules.neural.blocks import (SequenceStack, apply_mask, control_envelope,
                                   cycle_envelope, lowpass_sequence)
from modules.neural.model import NeuralSinger, ResidualFlow, StateHead, state_code
from modules.neural.source_filter import SourceFilter
from modules.optimizer import AdamWLinear


_DEFAULT_SPEAKER_STRENGTH = object()


class ScoreEncoder(nn.Module):
    """沿用整句位置注意力和 1 基音素索引。每个模型持有自己的权重。"""

    _token_notes = NeuralSinger._token_notes
    _validate = NeuralSinger._validate

    def __init__(self, config, vocabulary: int, speakers: int, languages: int, *, duration: bool):
        super().__init__()
        if min(vocabulary - 1, speakers, languages) < 1:
            raise ValueError('需要含 padding 的音素词表和至少一个歌手/语言')
        self.config = config
        from modules.neural.registration_contract import attach_registration_contract
        attach_registration_contract(self, config.model.registration_control_revision)
        width = config.model.hidden_size
        self.phone = nn.Embedding(vocabulary, width, padding_idx=0)
        self.speaker = nn.Embedding(speakers, width)
        if getattr(config.model, 'speaker_base_revision', 0) == 1:
            # 两端各自持有一个跨歌手共享的可训练先验；它不是歌手表均值，
            # 也不表示零初始化时已有自然歌唱能力。直接创建零张量不消费
            # 随机数，因此后续原模块的初始化及主随机流均保持原样。
            self.speaker_base = nn.Parameter(self.speaker.weight.new_zeros(width))
        self.language = nn.Embedding(languages, width)
        self.encoder = SequenceStack(config.model, config.model.encoder_layers)
        self.token_note = nn.Linear(2, width)
        self.frame_input = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width))
        self.duration = (nn.Sequential(nn.Linear(width, width), nn.SiLU(), AdamWLinear(width, 1))
                         if duration else None)

    def _speaker_condition(self, speaker_id, speaker_strength=_DEFAULT_SPEAKER_STRENGTH):
        """逐句计算底身份到指定歌手的插值，供全部身份入口复用。

        旧版本1保留学习型共享先验；版本2以完整训练歌手表的等权均值
        作为0%身份，不新增参数。缺省或全为1时直接返回原Embedding，
        不计算均值、不增加梯度或消费随机数。只有显式强度才检查数值；
        公开ONNX不增加此输入，保留固定歌手和外部歌手向量替换路径。
        """
        speaker = self.speaker(speaker_id)
        if speaker_strength is _DEFAULT_SPEAKER_STRENGTH:
            return speaker
        if (not isinstance(speaker_strength, torch.Tensor)
                or not speaker_strength.is_floating_point()
                or speaker_strength.layout != torch.strided
                or speaker_strength.ndim != 1
                or speaker_strength.shape != speaker_id.shape):
            raise ValueError('speaker_strength 必须为与 speaker_id 同批次的浮点[B]张量')
        # 合并回传两个判定，避免在每项检查上各自等待设备。先检查原精度，
        # 再匹配Embedding精度，防止非法值被类型转换掩盖。
        valid = (torch.isfinite(speaker_strength)
                 & (speaker_strength >= 0.) & (speaker_strength <= 1.)).all()
        valid, changed = torch.stack((valid, speaker_strength.ne(1.).any())).detach().cpu().tolist()
        if not valid:
            raise ValueError('speaker_strength 必须为[0,1]内的有限浮点数')
        if not changed:
            return speaker
        if getattr(self.config.model, 'speaker_base_revision', 0) == 2:
            # 歌手表每行都是一个真实训练身份，没有padding行；必须使用
            # 完整表等权平均，不能按当前批次、选线子集或曝光频率加权。
            # 先以float64累积和求均值，再转回原Embedding精度。均值不
            # 缓存、不detach，保证权重更新后即时生效，所有行均可获梯度。
            base = self.speaker.weight.mean(dim=0, dtype=torch.float64).to(dtype=speaker.dtype)
        elif hasattr(self, 'speaker_base'):
            base = self.speaker_base
        else:
            raise ValueError('speaker_base_revision=0 仅支持100%歌手强度；请显式使用版本1或2')
        strength = speaker_strength.to(device=speaker.device, dtype=speaker.dtype)[:, None]
        # 版本1沿用原先验及原运算次序；版本2的0%梯度等分到全部歌手行。
        # 混合批次的每句话始终只使用自己的一个强度，不跨句广播。
        return (1. - strength) * base + strength * speaker

    def encode_tokens(self, tokens, speaker_id, language_id, note_midi, note_rest,
                      speaker_strength=_DEFAULT_SPEAKER_STRENGTH):
        mask = tokens != 0
        hidden = (self.phone(tokens) + self._speaker_condition(speaker_id, speaker_strength)[:, None]
                  + self.language(language_id)[:, None])
        hidden = self.encoder(apply_mask(hidden, mask), mask)
        duration = self.duration(hidden).squeeze(-1) if self.duration is not None else None
        notes = torch.stack((note_midi / 127., note_rest.float()), -1)
        return apply_mask(hidden + self.token_note(notes), mask), duration

    def encode_score(self, batch):
        """保持原帧展开与运算顺序，只将可选整句强度送至同一身份入口。"""
        midi, rest = self._token_notes(batch)
        tokens, duration = self.encode_tokens(batch['tokens'], batch['speaker_id'],
            batch['language_id'], midi, rest,
            speaker_strength=batch.get('speaker_strength', _DEFAULT_SPEAKER_STRENGTH))
        padded = F.pad(tokens, (0, 0, 1, 0))
        frames = padded.gather(1, batch['mel2ph'].unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        features = torch.stack((batch['note_midi'] / 127., batch['note_rest'].float(),
            batch['note_phase'], batch['phone_phase'], torch.log1p(batch['note_duration']),
            torch.sin(2 * math.pi * batch['phone_phase']), torch.cos(2 * math.pi * batch['phone_phase'])), -1)
        return apply_mask(frames + self.frame_input(features), batch['frame_mask']), duration


class VarianceSinger(ScoreEncoder):
    """从用户音符/音素学习时长、音分、清浊和低维发声状态。"""

    _override = NeuralSinger._override
    predict_durations = NeuralSinger.predict_durations

    def __init__(self, config, vocabulary, speakers, languages):
        super().__init__(config, vocabulary, speakers, languages, duration=True)
        m = config.model
        self.prior = StateHead(m)
        # 显式迁移时，调用方会在载入成熟父EMA后把同一prior原字节复制到
        # legacy_prior。版本1/2只保留成熟父的17轴；版本3复用完全相同的
        # 参数键和形状，从零学习17轴，不能冻结随机副本。默认版本0没有
        # 新模块或额外权重；deepcopy不额外消耗随机数，旧初始化顺序保持。
        self.legacy_prior = (deepcopy(self.prior).requires_grad_(m.variance_carrier_branch_revision == 3)
                             if m.variance_carrier_branch_revision else None)
        if self.legacy_prior is not None and m.variance_carrier_branch_revision in (1, 2):
            self.legacy_prior.eval()
            self.encoder.eval()
        if m.variance_vibrato_revision == 1:
            # 新训入口与显式暖启迁移采用相同的可学习物理起点；不能只在
            # 研究脚本中重置，导致正式从零训练仍从100cents大幅摆动开始。
            # 旧版0及旧断点strict加载保持原权重，这不是实录标签或学习证据。
            with torch.no_grad():
                self.prior.mean.weight[10:12].zero_()
                self.prior.mean.bias[10] = math.atanh(5.5 / 6. - 1.)
                self.prior.mean.bias[11] = math.atanh(5. / 100. - 1.)
        self.planner = SequenceStack(m, m.phonator_layers, STATE_DIM)
        # 音高、清浊及周期性是直接预测目标，在定义层时标记为 AdamW。
        self.pitch = AdamWLinear(m.hidden_size, 3)
        self.periodicity = AdamWLinear(m.hidden_size, 1)
        probability = m.voicing_threshold
        self.voicing_logit_threshold = math.log(probability / (1. - probability))
        nn.init.normal_(self.pitch.weight, std=.001)
        nn.init.zeros_(self.pitch.bias)
        self.phase = AdamWLinear(m.hidden_size, 1)
        self.phase_state = nn.Linear(STATE_DIM - 2, m.hidden_size)
        # 这九项输出只与分析器定义的代理比较，不直接赋值给具名声乐控制。
        self.acoustic_proxy = AdamWLinear(CONTROL_DIM, 9)

    def train(self, mode=True):
        """旧1/2固定父表征及dropout；新3让两份状态头与编码器正常随模式切换。"""
        super().train(mode)
        if (self.legacy_prior is not None
                and self.config.model.variance_carrier_branch_revision in (1, 2)):
            self.legacy_prior.eval()
            self.encoder.eval()
            # 第二段若将整个载波prior冻结，连其dropout也固定，避免训练时
            # 仍随机改变已经选定的载波；第一段可训练prior继续使用原dropout。
            if not any(parameter.requires_grad for parameter in self.prior.parameters()):
                self.prior.eval()
            # 版本2固定已冻结规划器的随机层。其参数虽然没有更新，Dropout
            # 仍会扰动载波训练的慢轮廓；旧版本0/1保留原训练行为。
            if (self.config.model.variance_carrier_branch_revision >= 2
                    and not any(p.requires_grad for p in self.planner.parameters())):
                self.planner.eval()
        return self

    def predict(self, batch, overrides=None):
        content, duration = self.encode_score(batch)
        mask = batch['frame_mask']
        # 仅新3切断载波损失到共享编码器的直接反传；prior的全部内部运算
        # 仍参与求导，不能以no_grad或detach载波输出代替输入detach。
        carrier_content = (content.detach() if self.config.model.variance_carrier_branch_revision == 3
                           else content)
        distribution = self.prior(carrier_content, mask)
        code = state_code(distribution, registration_control_revision=self.config.model.registration_control_revision)
        if self.legacy_prior is not None:
            fixed_distribution = self.legacy_prior(content, mask)
            fixed = state_code(fixed_distribution,
                               registration_control_revision=self.config.model.registration_control_revision)
            code = torch.cat((fixed[..., :10], code[..., 10:12], fixed[..., 12:]), -1)
        code = self._override(code, overrides)
        stride = max(1, round(.25 * self.config.audio['sample_rate'] / self.config.audio['hop_size']))
        slow = control_envelope(code[..., 10:12], mask, stride)
        code = torch.cat((code[..., :10], slow, code[..., 12:]), -1)
        rate = (slow[..., 0].float() + 1.) * 6.
        if self.config.model.variance_carrier_branch_revision == 3:
            # phase有content直连和17轴条件两条上游，必须同时断开。只detach
            # 输入，phase_state/phase的权重和速率积分路径继续获得真实梯度。
            stable17 = torch.cat((code[..., :10], code[..., 12:]), -1)
            phase_content = content.detach() + self.phase_state(stable17.detach())
        else:
            # 旧0/1/2保留原表达式、运算次序、Dropout随机消耗与梯度路径。
            phase_content = content + self.phase_state(torch.cat((code[..., :10], code[..., 12:]), -1))
        dt = self.config.audio['hop_size'] / self.config.audio['sample_rate']
        revision = self.config.model.variance_vibrato_revision
        if revision == 0:
            # 默认分支保留原运算次序与整句初相，旧断点不会静默改变声音。
            summary = (phase_content * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            phase = (torch.cumsum(rate.double() * (2. * math.pi * dt), dim=1)
                     + math.pi * self.phase(summary).float().tanh()).float()
            extent = cycle_envelope(code[..., 11:12], phase)
        else:
            from modules.neural.vibrato_phase import note_cycle_envelope, note_phase_clock
            # FP64先拆分整数周期，sin只接收圈内float相位；幅度锚点使用独立
            # cycles，不能从wrapped相位推回周期。revision0继续沿用原路径。
            phase, starts, cycles = note_phase_clock(rate, self.phase(phase_content).squeeze(-1), batch,
                                                     seconds_per_frame=dt, wrapped=True)
            extent = note_cycle_envelope(code[..., 11:12], phase, starts, cycles=cycles)
        code = torch.cat((code[..., :11], extent, code[..., 12:]), -1)
        planner_code = code
        if self.config.model.variance_vibrato_condition_revision == 1:
            # 这两维仅负责后面的实际频率/幅度载波，不应同时改写慢轮廓。
            # 旧父在接近-1的零载波坐标训练；保持这个内部参考而保留公开
            # state的真实新rate/extent，不能靠伪造输出状态掩盖学习是否有效。
            planner_code = torch.cat((code[..., :10], -torch.ones_like(code[..., 10:12]), code[..., 12:]), -1)
        hidden = self.planner(content, mask, planner_code)
        pitch, voice, transition = self.pitch(hidden).float().unbind(-1)
        limit = self.config.model.pitch_limit_cents
        base = lowpass_sequence((limit * pitch.tanh()).unsqueeze(-1), mask, stride).squeeze(-1)
        edge = torch.minimum(batch['note_phase'], 1. - batch['note_phase']) * batch['note_duration']
        slide = 2. * limit * transition.tanh() * (1. - edge / .15).clamp(0., 1.) * mask
        vibrato = ((code[..., 11].float() + 1.) * 100. * phase.sin()) * (rate > 0.) * mask
        cents = (base + slide + vibrato) * mask
        pitched = mask & ~batch['note_rest']
        voiced = (voice >= self.voicing_logit_threshold) & pitched
        octaves = (batch['note_midi'].double() - 69.) / 12. + cents.double() / 1200.
        frequency = (440. * torch.exp2(octaves)).float()
        overrides_state = apply_mask(code, mask).float()
        result = {'f0': torch.where(voiced, frequency, 0.), 'f0_continuous': frequency,
                'voiced': voiced, 'voiced_logits': voice, 'pitch_cents': cents,
                'periodicity_logits': self.periodicity(hidden).squeeze(-1).float(),
                'duration_logits': duration, 'state': overrides_state,
                'base_cents': base, 'transition_cents': slide, 'vibrato_cents': vibrato,
                'proxy': self.acoustic_proxy(planner_code[..., :CONTROL_DIM]).float()}
        # 仅内部一致性目标读取实际声区分支的logits，不改变公开图输出。
        source = fixed_distribution if self.legacy_prior is not None else distribution
        result['registration_logits'] = source['registration_logits']
        if revision:
            # 仅训练/开发读取；公开ONNX仍是原27组输出，没有增加图输入。
            result['vibrato_phase'] = phase
            result['vibrato_rate_hz'] = rate
            result['vibrato_extent_cents'] = (code[..., 11].float() + 1.) * 100.
        return result

    def forward(self, batch, sample_posterior=False, compute_flow=False, *, step=0):
        self._validate(batch)
        return self.predict(batch)

    @torch.inference_mode()
    def infer(self, batch, overrides=None, **_):
        self._validate(batch)
        return self.predict(batch, overrides)


class ShallowReflow(ResidualFlow):
    """完整归一化频谱上的 rectified flow，沿 [t0,1] 学习和积分。"""

    def __init__(self, config, bins):
        super().__init__(config, bins)
        self.t0 = config.reflow_t0

    def training_loss(self, target, coarse, hidden, code, mask, *, backbone_grad=1., bridge_revision=1,
                      return_components=False):
        """默认保持原标量；显式请求时复用本次速度、原速度目标及原时间。

        components不重新前向、不重新抽样，也不从path反解expected_velocity。
        线性路径辅助与真实部署积分是不同目标，启用和迁移由训练调用方负责。
        """
        target = target.float()
        noise = torch.randn_like(target)
        time = self.t0 + (1. - self.t0) * torch.rand(target.shape[0], device=target.device)
        if bridge_revision == 1:
            # 原分支的随机抽样次序与运算顺序保持不变，旧检查点逐位复现。
            path = torch.lerp(noise, target, time[:, None, None])
            expected_velocity = target - noise
        elif bridge_revision == 2:
            from modules.neural.reflow_bridge import deployment_training_bridge
            path, expected_velocity = deployment_training_bridge(target, coarse, noise, time, self.t0)
        else:
            raise ValueError('未知浅层Reflow训练桥版本')
        if backbone_grad != 1.:
            hidden = torch.lerp(hidden.detach(), hidden, backbone_grad)
            code = torch.lerp(code.detach(), code, backbone_grad)
        predicted = self.velocity(path.to(hidden.dtype), time, hidden, coarse.detach(), code, mask)
        error = (predicted.float() - expected_velocity).square()
        weights = mask.unsqueeze(-1).expand_as(error)
        loss = (error * weights).sum() / weights.sum().clamp_min(1)
        if return_components:
            return {'loss': loss, 'predicted_velocity': predicted,
                    'expected_velocity': expected_velocity, 'time': time}
        return loss

    def integrate(self, coarse, hidden, code, mask, noise, steps):
        if steps < 1:
            raise ValueError('浅层 Reflow 至少需要一步')
        current = apply_mask(torch.lerp(noise, coarse, self.t0), mask)
        delta = (1. - self.t0) / steps
        for index in range(steps):
            time = torch.full((current.shape[0],), self.t0 + index * delta, device=current.device)
            first = self.velocity(current, time, hidden, coarse, code, mask)
            proposal = apply_mask(current + delta * first, mask)
            last = self.velocity(proposal, time + delta, hidden, coarse, code, mask)
            current = apply_mask(current + .5 * delta * (first + last), mask)
        return current


class AcousticSinger(ScoreEncoder):
    """声学模型只接受外部基频、清浊与状态。无音高预测头、无时长预测头。"""

    def __init__(self, config, vocabulary, speakers, languages):
        super().__init__(config, vocabulary, speakers, languages, duration=False)
        m = config.model
        bins = config.audio['num_mels']
        self.conditions = nn.Sequential(nn.Linear(2, m.hidden_size), nn.SiLU(), nn.Linear(m.hidden_size, m.hidden_size))
        self.phonator = SequenceStack(m, m.phonator_layers, STATE_DIM)
        self.mel = AdamWLinear(m.hidden_size, bins)
        self.flow = ShallowReflow(m, bins)
        self.wave_source = SourceFilter(config.audio['sample_rate'], config.audio['hop_size'],
                                        revision=m.source_filter_revision)
        # 直接输出发声器使用的物理参数，沿用此头的专用初始化。
        self.source_filter = AdamWLinear(m.hidden_size, 8)
        nn.init.zeros_(self.source_filter.bias)
        nn.init.normal_(self.source_filter.weight, std=.01)
        # 未提供唱法状态时使用注册表中立点。它是外部条件默认值，无人工声乐标签。
        from basics.controls import CONTINUOUS
        state = torch.tensor(neutral_state_values(m.registration_control_revision))
        self.register_buffer('neutral_state', state, persistent=False)
        if m.acoustic_identity_revision in (1, 2):
            # 使用现有speaker表，而非创建第二份可独立漂移的身份表。
            # 构造零残差时不消耗主随机流；旧父迁移后，未更新模型的原输出
            # 与随机状态保持，不能用随机新增权重把音色强度直接翻倍。
            with torch.random.fork_rng(devices=[]):
                self.identity_acoustic = nn.Linear(m.hidden_size, m.hidden_size, bias=False)
                self.identity_flow = nn.Linear(m.hidden_size, m.hidden_size, bias=False)
                nn.init.zeros_(self.identity_acoustic.weight)
                nn.init.zeros_(self.identity_flow.weight)
            if m.acoustic_identity_revision == 2:
                # 版本2在每层归一化之后再次提供同一身份，防止入口残差在
                # 多层归一化及状态调制中变弱。全零起点不改旧父的任何输出。
                from modules.neural.identity_film import create_identity_modulations
                self.identity_phonator = create_identity_modulations(m.hidden_size, m.phonator_layers)

    def conditions_from_recording(self, batch):
        """训练起点严格取记录原 F0/清浊。原始谱面和 RMVPE 数组都保留。"""
        voiced = batch['voiced'] & batch['frame_mask']
        f0 = torch.where(voiced, batch['f0'].float(), 0.)
        return f0, voiced, self.neutral_state.expand(*f0.shape, -1)

    @staticmethod
    def conditioning_features(f0, voiced):
        """有声音高使用对数尺度；清音帧同时屏蔽音高和周期指示。"""
        pitch = torch.where(voiced, torch.log2(f0.float().clamp_min(1.) / 440.), 0.)
        return torch.stack((pitch, voiced.float()), dim=-1)

    def render_external(self, batch, f0, voiced, state, *, noise=None, steps=0, condition_features=None):
        content, _ = self.encode_score(batch)
        mask = batch['frame_mask']
        f0 = torch.where(mask & voiced, f0.float(), 0.)
        voiced = voiced & mask
        if condition_features is None:
            condition_features = self.conditioning_features(f0, voiced)
        elif condition_features.shape != (*f0.shape, 2):
            raise ValueError('连续教师条件的批次或帧轴与声学输入不一致')
        # 过渡特征只在有来源的训练帧使用。渲染端的物理声源和声码器仍使用 F0/清浊契约。
        condition = apply_mask(condition_features.to(content.dtype), mask)
        state = apply_mask(state.to(content.dtype), mask)
        acoustic_content = content + self.conditions(condition)
        identity = None
        if self.config.model.acoustic_identity_revision in (1, 2):
            # 共享编码器保留原入口；独立身份在声学生成网络前重新注入。
            # 不能只加在最终Linear读出前，否则粗Mel只能得到与音素无关
            # 的固定频带偏置，无法学习同一歌手在不同元音上的共鸣变化。
            # 公开图的固定身份、runtime_id和外部emb必须替换同一来源。
            # 编码器、独立声学投影、逐层FiLM和Flow复用同一插值定义。
            # 不能让0%句子在此重新读回原歌手身份，绕过共享先验。
            identity = self._speaker_condition(batch['speaker_id'],
                batch.get('speaker_strength', _DEFAULT_SPEAKER_STRENGTH))[:, None]
            acoustic_content = acoustic_content + self.identity_acoustic(identity).to(content.dtype)
        if self.config.model.acoustic_identity_revision == 2:
            from modules.neural.identity_film import identity_phonator
            hidden = identity_phonator(self.phonator, apply_mask(acoustic_content, mask),
                                      mask, state, identity, self.identity_phonator)
        else:
            hidden = self.phonator(apply_mask(acoustic_content, mask), mask, state)
        flow_hidden = hidden
        if identity is not None:
            flow_hidden = apply_mask(hidden + self.identity_flow(identity).to(hidden.dtype), mask)
        normalized = apply_mask(self.mel(hidden), mask)
        if noise is not None:
            normalized = self.flow.integrate(normalized, flow_hidden, state, mask, noise.to(normalized), steps)
        mel = apply_mask(normalized * self.config.model.mel_std + self.config.model.mel_mean, mask)
        result = {'normalized_mel': normalized, 'mel': mel, 'f0': f0, 'voiced': voiced,
                  'hidden': hidden, 'state': state,
                  'source_filter': apply_mask(self.source_filter(hidden).float(), mask)}
        if self.config.model.acoustic_identity_revision in (1, 2):
            # 仅内部训练诊断使用；公开ONNX输出保持既有契约。
            result['flow_hidden'] = flow_hidden
        return result

    def forward(self, batch, sample_posterior=False, compute_flow=True, *, step=0):
        self._validate(batch, observation=True)
        if 'condition_f0' in batch:
            external = tuple(batch[name] for name in ('condition_f0', 'condition_voiced', 'condition_state'))
        else:
            external = self.conditions_from_recording(batch)
        output = self.render_external(batch, *external, condition_features=batch.get('condition_features'))
        flow = output['mel'].sum() * 0.
        if compute_flow:
            target = (batch['mel'].float() - self.config.model.mel_mean) / self.config.model.mel_std
            cfg = self.config.loss
            # 只在两个日程均已开始且代理显式开启时进入版本化辅助分支。
            # 关闭分支保留原调用形式，不传新关键字、不加零项、不改变随机序列。
            use_terminal = (getattr(cfg, 'flow_velocity_terminal', 0.) > 0. and cfg.flow > 0.
                            and step >= cfg.flow_start_step
                            and step >= cfg.flow_velocity_terminal_start_step)
            if use_terminal:
                if self.config.task != 'acoustic' or cfg.waveform_gradient_mode != 'source_only':
                    raise ValueError('线性Flow代理只支持Acoustic/source_only梯度边界')
                if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                    raise ValueError('线性Flow代理的一阶VJP尚未验收DDP，不允许静默多进程启用')
                revision = getattr(cfg, 'flow_velocity_terminal_revision', 1)
                if revision == 1:
                    from modules.neural.flow_velocity_terminal import flow_velocity_terminal_objective

                    parts = self.flow.training_loss(
                        target, output['normalized_mel'], output.get('flow_hidden', output['hidden']), output['state'],
                        acoustic_supervision_mask(batch), backbone_grad=cfg.flow_backbone_grad,
                        bridge_revision=cfg.reflow_bridge_revision, return_components=True)
                    flow = parts['loss']
                    # 版本1继续仅求原一次velocity图的Flow局部VJP，保留主图。
                    output['flow_velocity_terminal'] = flow_velocity_terminal_objective(
                        self.flow, parts, batch['mel'], acoustic_supervision_mask(batch),
                        logmel_threshold=cfg.flow_velocity_terminal_logmel_threshold)
                elif revision == 2:
                    from modules.neural.flow_start_terminal import flow_start_terminal_objective

                    # 原主Flow常规计算一次，不请求GT路径分量，也不求旧代理VJP。
                    flow = self.flow.training_loss(
                        target, output['normalized_mel'], output.get('flow_hidden', output['hidden']), output['state'],
                        acoustic_supervision_mask(batch), backbone_grad=cfg.flow_backbone_grad,
                        bridge_revision=cfg.reflow_bridge_revision)
                    # helper内detach训练forward条件，只额外求一次t0速度；局部
                    # Generator使用可恢复step确定的seed，不消耗主训练随机流。
                    texture_args = {}
                    endpoint_fraction = 0.
                    if getattr(cfg, 'flow_singing_endpoint_samples', 0) > 0:
                        from modules.neural.objective import warmup

                        endpoint_fraction = warmup(step, cfg.flow_singing_endpoint_start_step,
                                                  cfg.flow_singing_endpoint_warmup_steps)
                        # 平滑替换原纹理位置，而非再叠加一份同权重目标。默认0
                        # 分支不增加此键，也不改变原浮点乘法顺序。
                        output['flow_singing_endpoint_fraction'] = endpoint_fraction
                    if (getattr(cfg, 'flow_singing_texture', 0.) > 0.
                            and step >= cfg.singing_texture_start_step):
                        from modules.neural.objective import warmup

                        low_scale = cfg.flow_velocity_terminal * warmup(
                            step, cfg.flow_velocity_terminal_start_step,
                            cfg.flow_velocity_terminal_warmup_steps)
                        texture_scale = cfg.flow_singing_texture * warmup(
                            step, cfg.singing_texture_start_step, cfg.singing_texture_warmup_steps)
                        if endpoint_fraction > 0.:
                            texture_scale *= 1. - endpoint_fraction
                        texture_args = {
                            'texture_ratio': texture_scale / low_scale,
                            'texture_voiced': batch['voiced'], 'texture_audio': self.config.audio,
                            'texture_frequency_hz': cfg.singing_texture_frequency_hz,
                            'texture_window_frames': cfg.singing_texture_window_frames}
                    if (getattr(cfg, 'flow_singing_structure', 0.) > 0.
                            and step >= cfg.singing_structure_start_step):
                        from modules.neural.objective import warmup

                        low_scale = cfg.flow_velocity_terminal * warmup(
                            step, cfg.flow_velocity_terminal_start_step,
                            cfg.flow_velocity_terminal_warmup_steps)
                        structure_scale = cfg.flow_singing_structure * warmup(
                            step, cfg.singing_structure_start_step, cfg.singing_structure_warmup_steps)
                        if endpoint_fraction > 0.:
                            structure_scale *= 1. - endpoint_fraction
                        texture_args.update(
                            structure_ratio=structure_scale / low_scale,
                            structure_voiced=batch['voiced'], structure_mel2ph=batch['mel2ph'],
                            structure_audio=self.config.audio)
                    output['flow_velocity_terminal'] = flow_start_terminal_objective(
                        self.flow, output['normalized_mel'], output.get('flow_hidden', output['hidden']), output['state'],
                        batch['mel'], acoustic_supervision_mask(batch),
                        seed=self.config.training.seed+1009*step,
                        logmel_threshold=cfg.flow_velocity_terminal_logmel_threshold,
                        mel_mean=self.config.model.mel_mean, mel_std=self.config.model.mel_std,
                        **texture_args)
                    if endpoint_fraction > 0.:
                        from modules.neural.flow_singing_endpoint import flow_singing_endpoint_objective
                        from modules.neural.objective import warmup

                        texture_weight = cfg.flow_singing_texture * endpoint_fraction * warmup(
                            step, cfg.singing_texture_start_step, cfg.singing_texture_warmup_steps)
                        structure_weight = cfg.flow_singing_structure * endpoint_fraction * warmup(
                            step, cfg.singing_structure_start_step, cfg.singing_structure_warmup_steps)
                        if texture_weight > 0. or structure_weight > 0.:
                            # 执行策略与监督开关独立；未开启终点目标时不额外积分。
                            # 旧内存配置缺字段时也按用户指定采用新版，显式值才回退。
                            execution = getattr(self.config.training,
                                                'flow_singing_endpoint_execution', 'direct_trimmed')
                            if execution not in ('direct_trimmed', 'checkpointed'):
                                raise ValueError('未知真实终点执行策略，禁止静默回退')
                            endpoint = flow_singing_endpoint_objective(
                                self.flow, output['normalized_mel'], output.get('flow_hidden', output['hidden']),
                                output['state'], batch['mel'], acoustic_supervision_mask(batch),
                                batch['voiced'], self.config.training.seed + 1009 * step,
                                samples=cfg.flow_singing_endpoint_samples, steps=self.config.model.flow_steps,
                                audio=self.config.audio, mel_mean=self.config.model.mel_mean,
                                mel_std=self.config.model.mel_std, texture_weight=texture_weight,
                                structure_weight=structure_weight, structure_mel2ph=batch['mel2ph'],
                                texture_frequency_hz=cfg.singing_texture_frequency_hz,
                                texture_window_frames=cfg.singing_texture_window_frames,
                                frame_mask=batch['frame_mask'],
                                checkpointed=execution == 'checkpointed',
                                trim_padding=execution == 'direct_trimmed')
                            endpoint.update(texture_weight=texture_weight, structure_weight=structure_weight)
                            output['flow_singing_endpoint'] = endpoint
                else:
                    raise ValueError('未知Flow终点代理版本，禁止静默回退')
            else:
                flow = self.flow.training_loss(target, output['normalized_mel'], output.get('flow_hidden', output['hidden']), output['state'],
                                               acoustic_supervision_mask(batch), backbone_grad=self.config.loss.flow_backbone_grad,
                                               bridge_revision=self.config.loss.reflow_bridge_revision)
        output['flow_loss'] = flow
        return output

    @torch.inference_mode()
    def infer(self, batch, overrides=None, steps=None, seed=0, *, use_flow=True):
        self._validate(batch)
        f0, voiced, state = (batch[name] for name in ('condition_f0', 'condition_voiced', 'condition_state'))
        generator = torch.Generator(device=f0.device).manual_seed(seed)
        noise = torch.randn((*f0.shape, self.config.audio['num_mels']), device=f0.device,
                            generator=generator) if use_flow else None
        return self.render_external(batch, f0, voiced, state, noise=noise,
                                    steps=self.config.model.flow_steps if steps is None else steps)
