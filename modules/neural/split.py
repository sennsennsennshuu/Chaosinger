"""v3分体VAR/ACO：唯一物理状态、原谱面时轴和逐层身份条件。

forward仅做模型计算，不读取分析器空头、不隐式创建监督、不包含任何loss。
训练目标、随机波形裁剪与声码器VJP由训练模块显式编排。
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from basics.contract import (DYNAMICS_NAMES, HF_APERIODIC_NAMES, HF_HARMONIC_NAMES,
    ONSET_NAMES, ORAL_NAMES, STATE_DIM, STATE_FIELDS, STATE_INDEX, STATE_NAMES,
    attach_contract, decode_state, encode_state, validate_state)
from modules.neural.blocks import SequenceStack, apply_mask, lowpass_sequence
from modules.neural.identity_film import create_identity_modulations, identity_phonator
from modules.neural.model import StateHead, model_depth, note_phase_clock
from modules.neural.flow import ResidualFlow
from modules.neural.source_filter import SourceFilter
from modules.neural.oral_gain import gain_decoupled_forward
from modules.optimizer import AdamWLinear


class ScoreEncoder(nn.Module):
    """1基mel2ph展开；DUR 独立接收展开前的字词谱面，逐帧声学条件仍按原对齐展开。"""
    def __init__(self, config, vocabulary, speakers, languages, *, duration=True):
        super().__init__()
        if min(vocabulary - 1, speakers, languages) < 1:
            raise ValueError('需要含padding的音素词表及至少一个歌手/语言')
        if getattr(config, 'schema_version', None) != 3:
            raise ValueError('v3模型要求显式schema_version=3，拒绝旧配置混载')
        self.config = config
        attach_contract(self)
        m, width = config.model, config.model.hidden_size
        if not 0. < m.pitch_limit_cents <= STATE_FIELDS[STATE_INDEX['base_cents']].upper:
            raise ValueError('pitch_limit_cents必须在(0,1200]内，不能超出v3固定物理状态范围')
        self.phone = nn.Embedding(vocabulary, width, padding_idx=0)
        self.speaker = nn.Embedding(speakers, width)
        self.language = nn.Embedding(languages, width)
        self.encoder = SequenceStack(m, m.encoder_layers, total_layers=model_depth(m))
        self.token_note = nn.Linear(2, width)
        self.frame_input = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width))
        # 输出头的所有矩阵都显式标记AdamW，不能让头内第一层误入Muon。
        self.duration = (nn.Sequential(AdamWLinear(width + 5, width), nn.SiLU(), AdamWLinear(width, 1))
                         if duration else None)

    def _speaker_condition(self, speaker_id, speaker_strength=None):
        """0%严格为完整歌手表等权均值；所有身份入口复用此实现。"""
        speaker = self.speaker(speaker_id)
        if speaker_strength is None:
            return speaker
        if (not isinstance(speaker_strength, torch.Tensor) or not speaker_strength.is_floating_point()
                or speaker_strength.shape != speaker_id.shape or speaker_strength.device != speaker_id.device):
            raise ValueError('speaker_strength必须是同设备浮点[B]，禁止跨句广播')
        if not torch.onnx.is_in_onnx_export() and not torch.compiler.is_compiling():
            if not (torch.isfinite(speaker_strength) & (speaker_strength >= 0.) & (speaker_strength <= 1.)).all():
                raise ValueError('speaker_strength必须为[0,1]内有限数值')
        # 不缓存也不detach，训练后均值即时更新，0%梯度等分到每一行歌手表。
        # 导出选线/冻结子集时由导出器临时注入全体说话人底模均值，保持 0% 底模语义不变。
        exported_base = getattr(self, '_exported_speaker_base', None)
        if exported_base is None:
            base = self.speaker.weight.mean(0, dtype=torch.float64).to(speaker.dtype)
        else:
            base = exported_base.to(device=speaker.device, dtype=speaker.dtype)
        strength = speaker_strength.to(speaker.dtype)[:, None]
        return (1. - strength) * base + strength * speaker

    def _token_notes(self, batch):
        if 'token_note_midi' in batch and 'token_note_rest' in batch:
            return batch['token_note_midi'], batch['token_note_rest']
        count = batch['tokens'].shape[1]
        index = batch['mel2ph']
        pitched = batch['frame_mask'] & ~batch['note_rest']
        weights = torch.zeros((index.shape[0], count + 1), device=index.device)
        total = torch.zeros_like(weights)
        weights.scatter_add_(1, index, pitched.float())
        total.scatter_add_(1, index, batch['note_midi'].float() * pitched)
        return total[:, 1:] / weights[:, 1:].clamp_min(1.), weights[:, 1:] == 0

    def _validate(self, batch):
        required = ('tokens', 'mel2ph', 'speaker_id', 'language_id', 'frame_mask',
                    'note_midi', 'note_rest', 'note_phase', 'phone_phase', 'note_duration')
        missing = set(required) - batch.keys()
        if missing:
            raise ValueError(f'缺少模型输入：{sorted(missing)}')
        mask, tokens, index = batch['frame_mask'], batch['tokens'], batch['mel2ph']
        if (mask.dtype != torch.bool or mask.ndim != 2 or tokens.ndim != 2
                or tokens.shape[0] != mask.shape[0] or index.shape != mask.shape
                or tokens.dtype != torch.int64 or index.dtype != torch.int64):
            raise ValueError('需要bool[B,T]、int64[B,N] tokens和int64[B,T] mel2ph')
        for name in required:
            if batch[name].device != mask.device:
                raise ValueError(f'{name}与frame_mask必须位于同一设备')
        for name in ('note_midi', 'note_rest', 'note_phase', 'phone_phase', 'note_duration'):
            if batch[name].shape != mask.shape:
                raise ValueError(f'{name}必须与frame_mask同为[B,T]')
        if batch['note_rest'].dtype != torch.bool:
            raise ValueError('note_rest必须为bool[B,T]')
        for name in ('speaker_id', 'language_id'):
            if batch[name].dtype != torch.int64 or batch[name].shape != (mask.shape[0],):
                raise ValueError(f'{name}必须为int64[B]')
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            return
        invalid = [((tokens < 0) | (tokens >= self.phone.num_embeddings)).any(),
                   ((index < 0) | (index > tokens.shape[1]) | ((index == 0) & mask)).any(),
                   (mask.sum(1) == 0).any(), (tokens.ne(0).sum(1) == 0).any()]
        for name, embedding in (('speaker_id', self.speaker), ('language_id', self.language)):
            invalid.append(((batch[name] < 0) | (batch[name] >= embedding.num_embeddings)).any())
        if torch.stack(invalid).any():
            raise ValueError('音素/身份索引越界、有效mel2ph非1基或出现空样本')
        if (((F.pad(tokens, (1, 0)).gather(1, index) == 0) & mask).any()):
            raise ValueError('有效帧不能指向padding音素')
        for name in ('note_midi', 'note_phase', 'phone_phase', 'note_duration'):
            if not torch.isfinite(batch[name]).all():
                raise ValueError(f'{name}不能包含NaN/Inf')
        if (batch['note_duration'] < 0.).any():
            raise ValueError('note_duration不能为负数')
        pitched = mask & ~batch['note_rest']
        if (((batch['note_midi'] < 0.) | (batch['note_midi'] > 127.)) & pitched).any():
            raise ValueError('有效非休止帧的note_midi必须在[0,127]内')
        for name in ('note_phase', 'phone_phase'):
            if (((batch[name] < 0.) | (batch[name] > 1.)) & mask).any():
                raise ValueError(f'{name}有效帧必须在[0,1]内')

    def encode_tokens(self, tokens, speaker_id, language_id, note_midi, note_rest, speaker_strength=None,
                      duration_score=None):
        mask = tokens != 0
        hidden = self.phone(tokens) + self._speaker_condition(speaker_id, speaker_strength)[:, None]
        hidden = hidden + self.language(language_id)[:, None]
        hidden = self.encoder(apply_mask(hidden, mask), mask)
        duration = None
        if self.duration is not None:
            # 五列是组首、组尾、谱面总秒数、起音 MIDI、休止。只注入 DUR，
            # 不把真实 token_durations、帧数或已经排好的 mel2ph 送回时长头。
            if duration_score is None:
                zeros = torch.zeros_like(note_midi)
                duration_score = torch.stack((zeros, zeros, zeros, note_midi, note_rest.float()), -1)
            if not torch.onnx.is_in_onnx_export() and not torch.compiler.is_compiling():
                if (duration_score.shape != (*tokens.shape, 5) or duration_score.device != tokens.device
                        or not duration_score.is_floating_point()):
                    raise ValueError('duration_score 必须为同设备浮点 [B,N,5]')
            score = torch.where(mask[..., None], duration_score.float(), 0.)
            start, end, seconds, pitch, rest = score.unbind(-1)
            # 时长按四分之一秒归一后取 log1p；零保留给未知时长，休止单列。
            length = torch.log1p(seconds * 4.)
            cond = torch.stack((start, end, length, (pitch - 60.) / 12. * (1. - rest), rest), -1)
            duration = self.duration(torch.cat((hidden, cond.to(hidden.dtype)), -1)).squeeze(-1)
        notes = torch.stack((note_midi.float() / 127., note_rest.float()), -1)
        return apply_mask(hidden + self.token_note(notes), mask), duration

    def encode_score(self, batch):
        midi, rest = self._token_notes(batch)
        tokens, duration = self.encode_tokens(batch['tokens'], batch['speaker_id'], batch['language_id'],
            midi, rest, batch.get('speaker_strength'), batch.get('duration_score'))
        frames = F.pad(tokens, (0, 0, 1, 0)).gather(1,
            batch['mel2ph'].unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        features = torch.stack((batch['note_midi'].float() / 127., batch['note_rest'].float(),
            batch['note_phase'], batch['phone_phase'], torch.log1p(batch['note_duration']),
            torch.sin(2. * math.pi * batch['phone_phase']), torch.cos(2. * math.pi * batch['phone_phase'])), -1)
        return apply_mask(frames + self.frame_input(features.to(frames.dtype)), batch['frame_mask']), duration

    def predict_durations(self, tokens, speaker_id, language_id, note_midi, note_rest, speaker_strength=None,
                          duration_score=None):
        _, duration = self.encode_tokens(tokens, speaker_id, language_id, note_midi, note_rest,
                                         speaker_strength, duration_score)
        if duration is None:
            raise ValueError('ACO没有时长预测头')
        return torch.expm1(duration.float().clamp(0., 10.)).clamp_min(1e-4) * (tokens != 0)


class VarianceSinger(ScoreEncoder):
    """谱面到真实物理状态；颤音相位直接进入动态和高频预测，不做载波隔离。"""
    def __init__(self, config, vocabulary, speakers, languages):
        super().__init__(config, vocabulary, speakers, languages, duration=True)
        m = config.model
        self.prior = StateHead(m)
        offset = m.encoder_layers + m.state_layers
        self.planner = SequenceStack(m, m.phonator_layers, STATE_DIM,
            layer_offset=offset, total_layers=model_depth(m))
        self.refiner = SequenceStack(m, m.flow_layers, STATE_DIM,
            layer_offset=offset + m.phonator_layers, total_layers=model_depth(m),
            ffn_multiplier=m.ffn_multiplier)

    @staticmethod
    def _override(code, overrides):
        if overrides is None:
            return code
        if not isinstance(overrides, dict) or set(overrides) != {'state', 'state_mask'}:
            raise ValueError('v3编辑必须同时提供state与逐轴state_mask')
        target, active = overrides['state'], overrides['state_mask']
        if (target.shape != code.shape or active.shape != code.shape
                or not target.is_floating_point() or not active.is_floating_point()):
            raise ValueError('编辑值与逐轴mask必须均为浮点[B,T,32]，不允许广播')
        if not torch.onnx.is_in_onnx_export() and not torch.compiler.is_compiling():
            if (not torch.isfinite(target).all() or not torch.isfinite(active).all()
                    or (target.abs() > 1.).any() or ((active < 0.) | (active > 1.)).any()):
                raise ValueError('编辑状态必须在[-1,1]，mask必须在[0,1]且均有限')
        return torch.lerp(code, target.to(code), active.to(code))

    def _realize(self, raw, batch, overrides=None):
        """将监督读出转成具名物理量，并构造唯一、真实参与后续层调制的状态。"""
        mask, m = batch['frame_mask'], self.config.model
        dt = self.config.audio['hop_size'] / self.config.audio['sample_rate']
        stride = max(1, round(.25 / dt))
        elapsed = batch['note_phase'].float() * batch['note_duration'].float()
        remaining = (1. - batch['note_phase'].float()) * batch['note_duration'].float()
        onset_gate = (1. - elapsed / .15).clamp(0., 1.)
        edge_gate = (1. - torch.minimum(elapsed, remaining) / .15).clamp(0., 1.)
        base = lowpass_sequence((m.pitch_limit_cents * raw['pitch'][..., :1].tanh()), mask, stride).squeeze(-1)
        onset = raw['onset']
        probabilities = onset[..., 4:].softmax(-1)
        values = {
            'f0': torch.zeros_like(base), 'base_cents': base,
            'transition_cents': 2. * m.pitch_limit_cents * raw['pitch'][..., 1].tanh() * edge_gate,
            'vibrato_cents': torch.zeros_like(base),
            'voiced': (raw['voicing'][..., 0].sigmoid() >= m.voicing_threshold).float(),
            'voicing_probability': raw['voicing'][..., 1].sigmoid(),
            'local_probability_mass': raw['periodicity_logits'].sigmoid(),
            'vibrato_rate_hz': 12. * raw['vibrato'][..., 0].sigmoid(),
            # 不再按周期冻结幅度，音符内可直接学习渐起、绽放和收尾包络。
            'vibrato_extent_cents': 200. * raw['vibrato'][..., 1].sigmoid(),
            'egg_contact_quotient': raw['egg'].sigmoid(),
            'onset_glide_cents': 2400. * onset[..., 0].tanh() * onset_gate,
            'onset_attack_slope': 100. * onset[..., 1].tanh() * onset_gate,
            'onset_glottal_stiffness': onset[..., 2].sigmoid(),
            'onset_breathy_ratio': onset[..., 3].sigmoid(),
        }
        values.update({'onset_' + name: probabilities[..., i] for i, name in enumerate(ONSET_NAMES)})
        values.update({name: raw['oral_projection'][..., i].tanh() for i, name in enumerate(ORAL_NAMES)})
        # 初次相位与真实渐变幅度直接进入AM/高频预测，不设-1中性载波旁路。
        phase = note_phase_clock(values['vibrato_rate_hz'], raw['phase_logits'], batch, seconds_per_frame=dt)
        features = torch.stack((phase.sin(), phase.cos(), values['vibrato_extent_cents'] / 200.), -1)
        coupled = torch.cat((raw['hidden'], features.to(raw['hidden'].dtype)), -1)
        hf, dynamics = self.prior.hf(coupled).float(), self.prior.dynamics(coupled).float()
        values.update({name: -50. + 70. * hf[..., i].tanh()
            for i, name in enumerate(HF_HARMONIC_NAMES + HF_APERIODIC_NAMES)})
        values.update(dyn_log_rms=-6. + 8. * dynamics[..., 0].tanh(),
                      dyn_velocity=100. * dynamics[..., 1].tanh(),
                      dyn_sf_ring=-20. + 60. * dynamics[..., 2].tanh())
        if overrides is not None:
            values = decode_state(self._override(encode_state(values), overrides))
            phase = note_phase_clock(values['vibrato_rate_hz'], raw['phase_logits'], batch, seconds_per_frame=dt)
            features = torch.stack((phase.sin(), phase.cos(), values['vibrato_extent_cents'] / 200.), -1)
            coupled = torch.cat((raw['hidden'], features.to(raw['hidden'].dtype)), -1)
            hf, dynamics = self.prior.hf(coupled).float(), self.prior.dynamics(coupled).float()
            values.update({name: -50. + 70. * hf[..., i].tanh()
                for i, name in enumerate(HF_HARMONIC_NAMES + HF_APERIODIC_NAMES)})
            values.update(dyn_log_rms=-6. + 8. * dynamics[..., 0].tanh(),
                          dyn_velocity=100. * dynamics[..., 1].tanh(),
                          dyn_sf_ring=-20. + 60. * dynamics[..., 2].tanh())
            values = decode_state(self._override(encode_state(values), overrides))
        values['vibrato_cents'] = values['vibrato_extent_cents'] * phase.sin() * (values['vibrato_rate_hz'] > 0.)
        # 三项独立有界并不保证合成F0落在契约域：例如E5+3600cents会超过4kHz。
        # 对超额音分先扣除base的可用预算，再扣transition预算；保留颤音FM及两项
        # 自身的范围，并用调整后的真实分解重新计算F0，禁止只裁频率伪造状态一致。
        # 1ppm余量覆盖FP32加减/exp2舍入，正常音域不会触发此联合边界投影。
        pitched = mask & ~batch['note_rest']
        maximum_f0 = STATE_FIELDS[STATE_INDEX['f0']].upper * (1. - 1e-6)
        maximum_cents = 1200. * math.log2(maximum_f0 / 440.) - (batch['note_midi'].float() - 69.) * 100.
        cents = values['base_cents'] + values['transition_cents'] + values['vibrato_cents']
        excess = (cents - maximum_cents).clamp_min(0.) * pitched
        base_budget = (values['base_cents'] - STATE_FIELDS[STATE_INDEX['base_cents']].lower).clamp_min(0.)
        base_reduction = torch.minimum(excess, base_budget)
        # 极值相减可能多出一个FP32 ULP；再次约束分解轴自身的声明边界。
        values['base_cents'] = (values['base_cents'] - base_reduction).clamp(
            STATE_FIELDS[STATE_INDEX['base_cents']].lower, STATE_FIELDS[STATE_INDEX['base_cents']].upper)
        transition_budget = (values['transition_cents'] - STATE_FIELDS[STATE_INDEX['transition_cents']].lower).clamp_min(0.)
        values['transition_cents'] = (values['transition_cents'] - torch.minimum(
            excess - base_reduction, transition_budget)).clamp(
            STATE_FIELDS[STATE_INDEX['transition_cents']].lower, STATE_FIELDS[STATE_INDEX['transition_cents']].upper)
        cents = values['base_cents'] + values['transition_cents'] + values['vibrato_cents']
        voiced = (values['voiced'] >= .5) & pitched
        frequency = (440. * torch.exp2((batch['note_midi'].double() - 69.) / 12. + cents.double() / 1200.)).float()
        values['f0'] = torch.where(voiced, frequency, 0.)
        values['voiced'] = voiced.float()
        values = {name: value * mask for name, value in values.items()}
        state = encode_state(values, mask)
        return {**values, 'voiced': voiced, 'f0_continuous': frequency * mask,
            'pitch_cents': cents * mask, 'vibrato_phase': phase, 'state': state, 'condition_state': state,
            'voiced_logits': raw['voicing'][..., 0] * mask,
            'voicing_logit': raw['voicing'][..., 1] * mask,
            'periodicity_logits': raw['periodicity_logits'] * mask,
            'onset_logits': apply_mask(onset[..., 4:], mask),
            'oral_polarity_logits': raw['oral_polarity_logits'] * mask[..., None, None]}

    def predict_with_hidden(self, batch, overrides=None):
        """公开同一次前向的末层特征，避免额外演唱层复制 VAR 的规划和编辑逻辑。"""
        content, duration = self.encode_score(batch)
        mask = batch['frame_mask']
        seed_hidden = self.prior.encode(content, mask)
        initial = self._realize(self.prior.project(seed_hidden, mask), batch, overrides)
        hidden = self.planner(seed_hidden, mask, initial['state'].to(seed_hidden.dtype))
        hidden = self.refiner(hidden, mask, initial['state'].to(hidden.dtype))
        result = self._realize(self.prior.project(hidden, mask), batch, overrides)
        result.update(log_duration=duration, duration_logits=duration,
            durations=torch.expm1(duration.float().clamp(0., 10.)).clamp_min(1e-4) * (batch['tokens'] != 0))
        return result, hidden

    def predict(self, batch, overrides=None):
        return self.predict_with_hidden(batch, overrides)[0]

    def forward(self, batch, overrides=None):
        self._validate(batch)
        return self.predict(batch, overrides)

    @torch.inference_mode()
    def infer(self, batch, overrides=None):
        if self.training:
            raise RuntimeError('推理前必须eval()以关闭Dropout和DropPath')
        return self.forward(batch, overrides)


class ShallowReflow(ResidualFlow):
    """公开名称保留；v3只保留唯一的部署初态一致积分实现。"""


class AcousticSinger(ScoreEncoder):
    """外部32维物理状态到Mel、双极性宏观包络和12维微观声源参数。"""
    def __init__(self, config, vocabulary, speakers, languages):
        super().__init__(config, vocabulary, speakers, languages, duration=False)
        m, bins = config.model, config.audio['num_mels']
        width = m.hidden_size
        self.conditions = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.state_encoder = SequenceStack(m, m.state_layers, STATE_DIM,
            layer_offset=m.encoder_layers, total_layers=model_depth(m))
        self.phonator = SequenceStack(m, m.phonator_layers, STATE_DIM,
            layer_offset=m.encoder_layers + m.state_layers, total_layers=model_depth(m))
        self.identity_acoustic = nn.Linear(width, width, bias=False)
        self.identity_flow = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.identity_acoustic.weight)
        nn.init.zeros_(self.identity_flow.weight)
        self.identity_phonator = create_identity_modulations(width, m.phonator_layers)
        self.mel = AdamWLinear(width, bins)
        self.flow = ShallowReflow(m, bins)
        self.source_filter = AdamWLinear(width, 12)
        nn.init.zeros_(self.source_filter.weight)
        nn.init.zeros_(self.source_filter.bias)
        self.macro_env = AdamWLinear(width, 12)
        nn.init.normal_(self.macro_env.weight, std=.01)
        nn.init.constant_(self.macro_env.bias, -4.)
        self.wave_source = SourceFilter(config.audio['sample_rate'], config.audio['hop_size'], revision=3)

    @staticmethod
    def conditioning_features(f0, voiced):
        pitch = torch.where(voiced, torch.log2(f0.float().clamp_min(1.) / 440.), 0.)
        return torch.stack((pitch, voiced.float()), -1)

    def conditions_from_recording(self, batch):
        """缺状态直接拒绝；禁止使用中性值伪造分析器没有给出的训练标签。"""
        if 'condition_f0' in batch or 'condition_voiced' in batch or 'condition_state' in batch:
            names = ('condition_f0', 'condition_voiced', 'condition_state')
        else:
            names = ('f0', 'voiced', 'state')
        if any(name not in batch for name in names):
            raise ValueError(f'ACO必须显式给全物理条件：{names}；不允许中性标签填充')
        return tuple(batch[name] for name in names)

    def _sample_state_jitter(self, state, frame_mask):
        """仅训练有梯度前向抽样；音高/清浊前五轴、真值和模型参数均不修改。

        std 和轴组读取 config.training；每句一个标准差，逐帧逐轴高斯增量。
        增量在成对增益前向外只生成一次；检查点重算与第二分支复用该张量。
        """
        if (not self.training or not torch.is_grad_enabled()
                or torch.onnx.is_in_onnx_export() or torch.jit.is_tracing()):
            return None
        training = getattr(self.config, 'training', None)
        # 内部无 TrainingConfig 的纯结构夹具不启用训练增强；正式入口必有该节。
        if training is None:
            return None
        lower = getattr(training, 'aco_state_jitter_std_min', .01)
        upper = getattr(training, 'aco_state_jitter_std_max', .02)
        # 配置在正式入口和 eager 增强编排中先校验；张量主干编译时不重做
        # Python math.isfinite，避免把配置常数转换成不可追踪的 torch 布尔输出。
        if not torch.compiler.is_compiling() and (
                any(type(value) not in (int, float) or not math.isfinite(value) for value in (lower, upper))
                or not 0. <= lower <= upper <= .1):
            raise ValueError('ACO state jitter std 必须为有限 0 <= min <= max <= 0.1')
        if upper == 0.:
            return None
        groups = getattr(training, 'aco_state_jitter_groups', None)
        allowed = {
            'all': range(5, STATE_DIM), 'voicing': range(5, 7), 'periodicity': range(6, 7),
            'vibrato': range(7, 9), 'glottal': range(9, 10), 'egg': range(9, 10),
            'hf_energy': range(10, 18), 'hf_harmonic': range(10, 14),
            'hf_aperiodic': range(14, 18), 'onset': range(18, 25),
            'dynamics': range(25, 28), 'oral_projection': range(28, 32)}
        if groups is not None and (not isinstance(groups, (list, tuple))
                or any(not isinstance(group, str) for group in groups)):
            raise ValueError('aco_state_jitter_groups 必须为物理组/轴名称列表或 None')
        axes = set(range(5, STATE_DIM)) if groups is None else set()
        for group in groups or ():
            if group in allowed:
                axes.update(allowed[group])
            elif group in STATE_INDEX and STATE_INDEX[group] >= 5:
                axes.add(STATE_INDEX[group])
            else:
                raise ValueError('ACO jitter 禁止音高/清浊主轴或未知组：' + group)
        if not axes:
            return None
        sigma = state.new_empty((state.shape[0], 1, 1), dtype=torch.float32).uniform_(lower, upper)
        delta = state.new_zeros(state.shape, dtype=torch.float32)
        selected = sorted(axes)
        delta[..., selected] = torch.randn((*state.shape[:2], len(selected)),
            device=state.device, dtype=torch.float32) * sigma
        return torch.where(frame_mask[..., None], delta, 0.)

    def render_external(self, batch, f0, voiced, state, *, noise=None, steps=0, state_jitter=None):
        """无loss、无detach的声学前向；noise仅指Mel网格，声码器噪声由外部管理。"""
        mask = batch['frame_mask']
        validate_state(state, mask)
        if (f0.shape != mask.shape or not f0.is_floating_point() or voiced.shape != mask.shape
                or voiced.dtype != torch.bool or f0.device != mask.device or voiced.device != mask.device):
            raise ValueError('ACO需要同设备浮点f0[B,T]、bool voiced[B,T]与32维状态')
        if not torch.onnx.is_in_onnx_export() and not torch.compiler.is_compiling():
            if not torch.isfinite(f0).all() or (f0 < 0.).any() or ((f0 <= 0.) & voiced & mask).any():
                raise ValueError('F0必须有限且非负，有声有效帧必须严格为正')
        content, _ = self.encode_score(batch)
        voiced = voiced & mask
        f0 = torch.where(voiced, f0.float(), 0.)
        code = state.float()
        if (self.training and torch.is_grad_enabled() and not torch.onnx.is_in_onnx_export()
                and not torch.jit.is_tracing()):
            delta = self._sample_state_jitter(state, mask) if state_jitter is None else state_jitter
            if delta is not None:
                if delta.shape != state.shape or delta.device != state.device:
                    raise ValueError('共享 state_jitter 必须与物理状态同设备同形')
                # 用拼接保证前五轴逐位不变；不在原条件或 state_target 上原地加噪。
                code = torch.cat((code[..., :5], (code[..., 5:] + delta[..., 5:]).clamp(-1., 1.)), -1)
        code = apply_mask(code, mask)
        acoustic = self.conditions(self.conditioning_features(f0, voiced).to(content.dtype))
        identity = self._speaker_condition(batch['speaker_id'], batch.get('speaker_strength'))[:, None]
        acoustic = apply_mask(content + acoustic + self.identity_acoustic(identity).to(content.dtype), mask)
        acoustic = self.state_encoder(acoustic, mask, code.to(content.dtype))
        hidden = identity_phonator(self.phonator, acoustic, mask, code.to(content.dtype),
                                    identity, self.identity_phonator)
        flow_hidden = apply_mask(hidden + self.identity_flow(identity).to(hidden.dtype), mask)
        coarse = apply_mask(self.mel(hidden).float(), mask)
        normalized = coarse
        if steps:
            if noise is None:
                raise ValueError('可重复Flow终点必须显式给Mel网格noise')
            normalized = self.flow.endpoint(coarse, flow_hidden, code, mask, noise, steps=steps)
        mel = apply_mask(normalized * self.config.model.mel_std + self.config.model.mel_mean, mask)
        macro = apply_mask(F.softplus(self.macro_env(hidden).float()), mask)
        return {'mel': mel, 'normalized_mel': normalized,
            'coarse_mel': apply_mask(coarse * self.config.model.mel_std + self.config.model.mel_mean, mask),
            'coarse_normalized_mel': coarse, 'hidden': hidden, 'flow_hidden': flow_hidden,
            'code': code, 'state': code, 'condition_state': code, 'f0': f0, 'voiced': voiced,
            'source_filter': apply_mask(self.source_filter(hidden).float(), mask),
            # 固定顺序为[pos0,neg0,rms0,...,pos3,neg3,rms3]；均为亚帧正幅值。
            'macro_env': macro, 'macro_pos_env': macro[..., 0::3],
            'macro_neg_env': macro[..., 1::3], 'macro_rms_env': macro[..., 2::3]}

    def forward(self, batch, f0=None, voiced=None, state=None, *, noise=None, steps=0):
        self._validate(batch)
        if f0 is None and voiced is None and state is None:
            f0, voiced, state = self.conditions_from_recording(batch)
        elif f0 is None or voiced is None or state is None:
            raise ValueError('显式声学条件必须同时提供f0、voiced和state')
        # D 的辅助增益图仅在带真实监督的训练前向启用；推理接口保持原合同。
        return gain_decoupled_forward(self, batch, f0, voiced, state, noise=noise, steps=steps)

    @torch.inference_mode()
    def infer(self, batch, f0, voiced, state, *, steps=None, seed=0, use_flow=True):
        if self.training:
            raise RuntimeError('推理前必须eval()以关闭Dropout和DropPath')
        self._validate(batch)
        output = self.render_external(batch, f0, voiced, state)
        if use_flow:
            generator = torch.Generator(device=f0.device).manual_seed(seed)
            count = self.config.model.flow_steps if steps is None else steps
            normalized = self.flow.sample(output['normalized_mel'], output['flow_hidden'], output['code'],
                batch['frame_mask'], steps=count, generator=generator)
            output['normalized_mel'] = normalized
            output['mel'] = apply_mask(normalized * self.config.model.mel_std + self.config.model.mel_mean,
                                       batch['frame_mask'])
        return output
