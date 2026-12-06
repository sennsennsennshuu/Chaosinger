"""神经发声系统：同构的具名后验/先验、共享发声器和条件残差流。"""
from __future__ import annotations

import math
from typing import Any
import torch
from torch import nn
from torch.nn import functional as F

from basics.config import Config
from basics.controls import (CATEGORIES, CONTINUOUS, CONTROL_DIM, REGISTRATION_STRENGTHS, STATE_DIM)
from basics.masking import acoustic_supervision_mask
from modules.neural.blocks import (SequenceStack, TimeEmbedding, apply_mask, expand_sequence,
                                   control_envelope, cycle_envelope, lowpass_sequence, pool_sequence)
from modules.optimizer import AdamWLinear


class StateHead(nn.Module):
    """所有音频反演信息都必须穿过这12条连续轴、4条独立声区强度和起音类别。"""
    def __init__(self, config, audio_input: int = 0):
        super().__init__()
        self.stride = config.state_stride
        self.audio_input = nn.Linear(audio_input, config.hidden_size) if audio_input else None
        self.sequence = SequenceStack(config, config.state_layers)
        # 状态分布的最终投影直接用 AdamW；序列隐藏层继续按 Muon 规则分流。
        self.mean = AdamWLinear(config.hidden_size, CONTROL_DIM)
        self.logstd = AdamWLinear(config.hidden_size, CONTROL_DIM)
        self.registration = AdamWLinear(config.hidden_size, len(CATEGORIES['registration']))
        self.onset = AdamWLinear(config.hidden_size, len(CATEGORIES['onset']))
        # 初始分布围绕操作中性点，不把初始化作为任何训练真值。
        encoded = torch.tensor([2 * (s.neutral - s.lower) / (s.upper - s.lower) - 1 for s in CONTINUOUS])
        nn.init.normal_(self.mean.weight, std=.01)
        with torch.no_grad():
            self.mean.bias.copy_(torch.atanh(encoded.clamp(-.95, .95)))
            self.logstd.bias.fill_(-2.)

    def forward(self, content: torch.Tensor, mask: torch.Tensor, observation: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if self.audio_input is not None:
            if observation is None:
                raise ValueError('后验需要训练录音观察；无参考推理必须使用先验')
            content = content + self.audio_input(observation)
        pooled, valid = pool_sequence(apply_mask(content, mask), mask, self.stride)
        pooled = self.sequence(pooled, valid)
        hidden = expand_sequence(pooled, valid, content.shape[1], self.stride)
        return {'mean': apply_mask(self.mean(hidden), mask),
                'logstd': self.logstd(hidden).float().clamp(-5, .5),
                'registration_logits': self.registration(hidden), 'onset_logits': self.onset(hidden)}


def state_code(distribution: dict[str, torch.Tensor], sample: bool = False, *,
               registration_control_revision: int = 2) -> torch.Tensor:
    mean = distribution['mean']
    if sample:
        mean = mean + distribution['logstd'].exp().to(mean.dtype) * torch.randn_like(mean)
    if type(registration_control_revision) is not int or registration_control_revision != 2:
        raise ValueError('新正式模型只支持独立声区revision2')
    # 四轴没有共享分母，互不争夺强度；起音仍是互斥的softmax。
    registration = distribution['registration_logits'].sigmoid()
    return torch.cat((mean.tanh(), registration,
                      distribution['onset_logits'].softmax(-1)), -1)


class ResidualFlow(nn.Module):
    """同一起点的条件 rectified flow；绝不从推理时不存在的目标 mel 初始化。"""
    def __init__(self, config, mel_bins: int):
        super().__init__()
        self.input = nn.Linear(mel_bins, config.hidden_size)
        self.coarse = nn.Linear(mel_bins, config.hidden_size)
        self.time = TimeEmbedding(config.hidden_size)
        self.sequence = SequenceStack(config, config.flow_layers, STATE_DIM)
        self.output = AdamWLinear(config.hidden_size, mel_bins)

    def velocity(self, x: torch.Tensor, time: torch.Tensor, hidden: torch.Tensor,
                 coarse: torch.Tensor, code: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.input(x) + self.coarse(coarse) + hidden + self.time(time)[:, None, :]
        return apply_mask(self.output(self.sequence(x, mask, code)), mask)

    def training_loss(self, target: torch.Tensor, coarse: torch.Tensor, hidden: torch.Tensor,
                      code: torch.Tensor, mask: torch.Tensor, *, backbone_grad: float = 1.) -> torch.Tensor:
        # coarse 的目标残差不反向修改 coarse；其自身由独立、显式的重建目标训练。
        residual = (target - coarse.detach()).float()
        noise = torch.randn_like(residual)
        time = torch.rand(target.shape[0], device=target.device, dtype=torch.float32)
        t = time[:, None, None]
        path = (1 - t) * noise + t * residual
        # 前向值保持原样，仅缩放通过 Flow 条件回到共享主干的梯度。
        if backbone_grad != 1.:
            hidden_fixed, code_fixed = hidden.detach(), code.detach()
            hidden = hidden_fixed + backbone_grad * (hidden - hidden_fixed)
            code = code_fixed + backbone_grad * (code - code_fixed)
        predicted = self.velocity(path.to(hidden.dtype), time, hidden, coarse.detach(), code, mask)
        error = (predicted.float() - (residual - noise)).square()
        weight = mask.unsqueeze(-1).expand_as(error)
        return (error * weight).sum() / weight.sum().clamp_min(1)

    def sample(self, coarse: torch.Tensor, hidden: torch.Tensor, code: torch.Tensor,
               mask: torch.Tensor, steps: int, generator: torch.Generator) -> torch.Tensor:
        if steps < 1:
            raise ValueError('flow 步数必须至少为 1')
        x = torch.randn(coarse.shape, device=coarse.device, dtype=coarse.dtype, generator=generator)
        # Heun 校正只使用当前预测，不读取目标录音；最后一步也执行正确的 t=1 端点评估。
        delta = 1. / steps
        for i in range(steps):
            time = torch.full((x.shape[0],), i * delta, device=x.device)
            v0 = self.velocity(x, time, hidden, coarse, code, mask)
            proposal = apply_mask(x + delta * v0, mask)
            v1 = self.velocity(proposal, time + delta, hidden, coarse, code, mask)
            x = apply_mask(x + .5 * delta * (v0 + v1), mask)
        return coarse + x


class NeuralSinger(nn.Module):
    """内容/身份是边界条件；原生可编辑状态只包含已登记的现代声乐参数。"""
    def __init__(self, config: Config, vocab_size: int, num_speakers: int, num_languages: int):
        super().__init__()
        if min(vocab_size - 1, num_speakers, num_languages) < 1:
            raise ValueError('需要含 padding 的音素词表和至少一个歌手/语言')
        self.config = config
        from modules.neural.registration_contract import attach_registration_contract
        attach_registration_contract(self, config.model.registration_control_revision)
        m = config.model
        width, mel_bins = m.hidden_size, config.audio['num_mels']
        self.phone = nn.Embedding(vocab_size, width, padding_idx=0)
        self.speaker = nn.Embedding(num_speakers, width)
        self.language = nn.Embedding(num_languages, width)
        self.token_note = nn.Linear(2, width)
        self.encoder = SequenceStack(m, m.encoder_layers)
        self.duration = nn.Sequential(nn.Linear(width, width), nn.SiLU(), AdamWLinear(width, 1))
        self.frame_input = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, width))
        self.prior = StateHead(m)
        self.posterior = StateHead(m, audio_input=mel_bins + 2)
        self.phonator = SequenceStack(m, m.phonator_layers, STATE_DIM)
        self.pitch = AdamWLinear(width, 3)
        # 初始输出围绕谱面，避免新增快速过渡头一开始就输出大幅音差。
        nn.init.normal_(self.pitch.weight, std=.001)
        nn.init.zeros_(self.pitch.bias)
        self.phase = AdamWLinear(width, 1)
        self.phase_state = nn.Linear(STATE_DIM - 2, width)
        self.pitch_condition = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width))
        self.mel = AdamWLinear(width, mel_bins)
        self.flow = ResidualFlow(m, mel_bins)
        # 这是统一模型内的训练辅助头，与发声器共用一个优化/保存/恢复入口。

    def _token_notes(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if 'token_note_midi' in batch and 'token_note_rest' in batch:
            return batch['token_note_midi'], batch['token_note_rest']
        token_count = batch['tokens'].shape[1]
        index = batch['mel2ph'].clamp(0, token_count)
        pitched = batch['frame_mask'] & ~batch['note_rest']
        count = torch.zeros((index.shape[0], token_count + 1), device=index.device)
        pitch = torch.zeros_like(count)
        count.scatter_add_(1, index, pitched.float())
        pitch.scatter_add_(1, index, batch['note_midi'].float() * pitched)
        return pitch[:, 1:] / count[:, 1:].clamp_min(1), count[:, 1:] == 0

    def encode_tokens(self, tokens: torch.Tensor, speaker_id: torch.Tensor, language_id: torch.Tensor,
                      note_midi: torch.Tensor, note_rest: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = tokens != 0
        note = torch.stack((note_midi / 127., note_rest.float()), -1)
        hidden = self.phone(tokens) + self.speaker(speaker_id)[:, None] + self.language(language_id)[:, None]
        hidden = self.encoder(apply_mask(hidden, mask), mask)
        log_duration = self.duration(hidden).squeeze(-1)
        # 时长比例从音素/身份上下文预测，不依赖训练时才有的精确 mel2ph 聚合音高。
        # 内容的音符信息在时长预测之后注入；训练和推理均从已确定的时间轴聚合。
        return apply_mask(hidden + self.token_note(note), mask), log_duration

    def predict_durations(self, tokens: torch.Tensor, speaker_id: torch.Tensor, language_id: torch.Tensor,
                          note_midi: torch.Tensor, note_rest: torch.Tensor) -> torch.Tensor:
        _, log_duration = self.encode_tokens(tokens, speaker_id, language_id, note_midi, note_rest)
        # 与训练的 log1p(帧数) 目标严格互逆；这里仅用于推理时的音符内比例。
        return torch.expm1(log_duration.float().clamp(0, 10)).clamp_min(1e-4) * (tokens != 0)

    def _validate(self, batch: dict[str, torch.Tensor], observation: bool = False) -> None:
        # 保留原输入规则和错误顺序，但将GPU判定合并回传；先验证索引安全
        # 再gather，避免动态布尔索引/nonzero和逐项设备同步拖慢完整训练步。
        from modules.neural.input_checks import validate_model_inputs
        validate_model_inputs(self, batch, observation)

    def encode_score(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        midi, rest = self._token_notes(batch)
        tokens, duration = self.encode_tokens(batch['tokens'], batch['speaker_id'], batch['language_id'], midi, rest)
        padded = F.pad(tokens, (0, 0, 1, 0))
        frames = padded.gather(1, batch['mel2ph'].unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        features = torch.stack((batch['note_midi'] / 127., batch['note_rest'].float(),
            batch['note_phase'], batch['phone_phase'], torch.log1p(batch['note_duration']),
            torch.sin(2 * math.pi * batch['phone_phase']), torch.cos(2 * math.pi * batch['phone_phase'])), -1)
        return apply_mask(frames + self.frame_input(features), batch['frame_mask']), duration

    def render(self, content: torch.Tensor, code: torch.Tensor, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        mask = batch['frame_mask']
        # 原始状态与实际应用状态分别保留；再次编辑时必须从原始状态出发，避免重复滤波。
        raw_code = code
        # rate/extent 是慢变包络，不能用逐帧 extent 偷运一个独立的颤音频率。
        envelope_stride = max(1, round(.25 * self.config.audio['sample_rate'] / self.config.audio['hop_size']))
        envelope = control_envelope(code[..., 10:12], mask, envelope_stride)
        code = torch.cat((code[..., :10], envelope, code[..., 12:]), -1)
        rate = ((code[..., 10].float() + 1) * 6.).clamp_min(0)
        dt = self.config.audio['hop_size'] / self.config.audio['sample_rate']
        # 相位协调读取内容和非振荡状态；避免“先用幅度算hidden、再用相位决定幅度”的循环依赖。
        phase_context = content + self.phase_state(torch.cat((code[..., :10], code[..., 12:]), -1))
        summary = (phase_context * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        phase_offset = math.pi * self.phase(summary).float().tanh()
        # 整句积分使用 float64 累加，避免 Torch 和 ORT 的不同前缀求和顺序
        # 在长乐句上放大相位舍入误差。应用到幅度与音高的相位仍为 float32。
        phase = (torch.cumsum(rate.double() * (2 * math.pi * dt), dim=1) + phase_offset).float()
        # 例如0.01Hz时，一句内通常不满一个周期，不能再由1Hz幅度起伏偷运1Hz音高周期。
        held_extent = cycle_envelope(code[..., 11:12], phase)
        code = torch.cat((code[..., :11], held_extent, code[..., 12:]), -1)
        hidden = self.phonator(content, mask, code)
        raw = self.pitch(hidden).float()
        # 基础音准仅有约 4 Hz 的状态更新率。持续颤音不能由自由逐帧残差另走一条捷径。
        stride = max(1, round(.25 * self.config.audio['sample_rate'] / self.config.audio['hop_size']))
        base_cents = lowpass_sequence((self.config.model.pitch_limit_cents * raw[..., :1].tanh()), mask, stride).squeeze(-1)
        # 快速换音只在音符两端约 150ms 内开放；稳态段归零，既可学滑音又不绕过持续颤音。
        elapsed = batch['note_phase'].float() * batch['note_duration'].float()
        remaining = (1 - batch['note_phase'].float()) * batch['note_duration'].float()
        transition_gate = (1 - torch.minimum(elapsed, remaining) / .15).clamp(0, 1)
        transition_cents = (2 * self.config.model.pitch_limit_cents * raw[..., 2].tanh() * transition_gate * mask)
        extent = (code[..., 11].float() + 1) * 100.
        vibrato_cents = torch.where(rate > 0, extent * torch.sin(phase), torch.zeros_like(extent)) * mask
        cents = (base_cents + transition_cents + vibrato_cents) * mask
        voiced_logits = raw[..., 1]
        # 残差音分在转频率前保留双精度，避免叠到较大的 MIDI 数后提前舍入。
        octaves = (batch['note_midi'].double() - 69.) / 12. + cents.double() / 1200.
        f0_unvoiced = (440. * torch.exp2(octaves)).float()
        pitched = mask & ~batch['note_rest']
        voiced = (voiced_logits.sigmoid() >= .5) & pitched
        f0 = torch.where(voiced, f0_unvoiced, torch.zeros_like(f0_unvoiced))
        pitch_features = torch.stack(((base_cents + transition_cents) / self.config.model.pitch_limit_cents,
                                      vibrato_cents / 200, voiced_logits.sigmoid() * pitched), -1)
        acoustic_hidden = apply_mask(hidden + self.pitch_condition(pitch_features.to(hidden.dtype)), mask)
        normalized = apply_mask(self.mel(acoustic_hidden), mask)
        mel = apply_mask(normalized * self.config.model.mel_std + self.config.model.mel_mean, mask)
        return {'mel': mel, 'normalized_mel': normalized, 'hidden': acoustic_hidden,
                'f0': f0, 'f0_continuous': f0_unvoiced, 'voiced': voiced, 'voiced_logits': voiced_logits,
                'pitch_cents': cents, 'base_cents': base_cents, 'transition_cents': transition_cents,
                'vibrato_cents': vibrato_cents, 'code': code, 'raw_code': raw_code}

    def forward(self, batch: dict[str, torch.Tensor], sample_posterior: bool = True,
                compute_flow: bool = True, *, step: int = 0) -> dict[str, Any]:
        self._validate(batch, observation=True)
        content, duration = self.encode_score(batch)
        mask = batch['frame_mask']
        prior = self.prior(content, mask)
        # 观测 F0 仅用于音频反演，永不送入先验或共享发声器的边界条件。
        observed_cents = 1200 * torch.log2(batch['f0'].float().clamp_min(1) / 440.) - (batch['note_midi'] - 69) * 100
        observed_cents = torch.where(batch['voiced'], observed_cents / 1200., torch.zeros_like(observed_cents)).clamp(-4, 4)
        observed = torch.cat(((batch['mel'] - self.config.model.mel_mean) / self.config.model.mel_std,
                              observed_cents.unsqueeze(-1), batch['voiced'].unsqueeze(-1).float()), -1)
        posterior = self.posterior(content, mask, apply_mask(observed, mask))
        revision = self.config.model.registration_control_revision
        prior_code = state_code(prior, registration_control_revision=revision)
        posterior_code = state_code(posterior, sample_posterior, registration_control_revision=revision)
        prior_render = self.render(content, prior_code, batch)
        posterior_render = self.render(content, posterior_code, batch)
        prior_code, posterior_code = prior_render['code'], posterior_render['code']
        flow_loss = content.sum() * 0.
        if compute_flow:
            target = (batch['mel'] - self.config.model.mel_mean) / self.config.model.mel_std
            # 同一步的两路都参与细化训练，避免随机选路悄悄改变目标。
            flow_loss = self.flow.training_loss(torch.cat((target, target)),
                torch.cat((prior_render['normalized_mel'], posterior_render['normalized_mel'])),
                torch.cat((prior_render['hidden'], posterior_render['hidden'])),
                torch.cat((prior_code, posterior_code)),
                torch.cat((acoustic_supervision_mask(batch), acoustic_supervision_mask(batch))),
                backbone_grad=self.config.loss.flow_backbone_grad)
        return {'prior': prior_render, 'posterior': posterior_render, 'state_prior': prior,
                'state_posterior': posterior, 'log_duration': duration, 'flow_loss': flow_loss}

    def _override(self, code: torch.Tensor, values: dict[str, torch.Tensor] | None) -> torch.Tensor:
        """逐轴覆盖实际生成状态；不广播mask、不重缩放、不补剩余配额。"""
        if not values:
            return code
        if 'registration_weights' in values or 'registration' in values:
            raise ValueError('新正式模型只允许registration_strengths，拒绝旧声区权重/类别')
        result = code.clone()
        exporting = torch.onnx.is_in_onnx_export()
        if 'controls' in values:
            target, mask = values['controls'].to(code), values['control_mask'].to(code)
            if not exporting:
                if target.shape != code[..., :CONTROL_DIM].shape or mask.shape != target.shape:
                    raise ValueError('覆盖控制的维度/时间轴不一致')
                if (not torch.isfinite(target).all() or not torch.isfinite(mask).all()
                        or (target.abs() > 1).any() or ((mask < 0) | (mask > 1)).any()):
                    raise ValueError('归一化声乐参数/有效掩码超出范围')
            result[..., :CONTROL_DIM] = result[..., :CONTROL_DIM] * (1 - mask) + target * mask
        if REGISTRATION_STRENGTHS in values:
            target, axis_mask = values[REGISTRATION_STRENGTHS], values['registration_mask']
            if not exporting:
                expected = (*code.shape[:2], 4)
                if (target.shape != expected or axis_mask.shape != expected
                        or not target.is_floating_point() or not axis_mask.is_floating_point()):
                    raise ValueError('独立声区与逐轴mask必须为浮点[B,T,4]，禁止广播')
                if (not torch.isfinite(target).all() or not torch.isfinite(axis_mask).all()
                        or ((target < 0) | (target > 1)).any()
                        or ((axis_mask != 0) & (axis_mask != 1)).any()):
                    raise ValueError('图内声区必须有限且强度在[0,1]、mask为0/1；NaN仅允许在乐谱层')
            result[..., 12:16] = torch.where(axis_mask.to(device=code.device).bool(), target.to(code), code[..., 12:16])
        if 'onset' in values:
            index, mask = values['onset'], values['onset_mask']
            if not exporting:
                if (index.dtype != torch.int64 or index.shape != code.shape[:2] or mask.shape != index.shape
                        or not mask.is_floating_point() or not torch.isfinite(mask).all()
                        or ((mask != 0) & (mask != 1)).any()
                        or (((index < 0) | (index >= 3)) & mask.bool()).any()):
                    raise ValueError('onset类别索引或mask无效')
            active = mask.to(device=code.device).bool()
            safe_index = torch.where(active, index.to(device=code.device), 0)
            one_hot = F.one_hot(safe_index, 3).to(code)
            result[..., 16:19] = torch.where(mask.to(device=code.device).bool().unsqueeze(-1), one_hot, code[..., 16:19])
        return result

    @torch.inference_mode()
    def infer(self, batch: dict[str, torch.Tensor], overrides: dict[str, torch.Tensor] | None = None,
              steps: int | None = None, seed: int = 0, *, use_flow: bool = True) -> dict[str, torch.Tensor]:
        if self.training:
            raise RuntimeError('推理前需要 model.eval()，保证 dropout 与训练模式明确')
        self._validate(batch)
        content, _ = self.encode_score(batch)
        prior = self.prior(content, batch['frame_mask'])
        code = self._override(state_code(prior, registration_control_revision=self.config.model.registration_control_revision), overrides)
        rendered = self.render(content, code, batch)
        code = rendered['code']
        generator = torch.Generator(device=content.device).manual_seed(seed)
        # 未进入 flow 训练阶段的 checkpoint 不使用随机初始化的残差网络污染 coarse 输出。
        normalized = rendered['normalized_mel']
        if use_flow:
            normalized = self.flow.sample(normalized, rendered['hidden'], code,
                batch['frame_mask'], self.config.model.flow_steps if steps is None else steps, generator)
        mel = apply_mask(normalized * self.config.model.mel_std + self.config.model.mel_mean, batch['frame_mask'])
        if not torch.isfinite(mel).all() or not torch.isfinite(rendered['f0']).all():
            raise FloatingPointError('生成的 mel/F0 出现非有限值，拒绝写出无效音频')
        return {'mel': mel, 'f0': rendered['f0'], 'voiced': rendered['voiced'], 'controls': code[..., :CONTROL_DIM],
                'registration': code[..., CONTROL_DIM:CONTROL_DIM + 4], 'onset': code[..., CONTROL_DIM + 4:],
                'base_cents': rendered['base_cents'], 'transition_cents': rendered['transition_cents'],
                'vibrato_cents': rendered['vibrato_cents'], 'pitch_cents': rendered['pitch_cents']}
