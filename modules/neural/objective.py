"""显式总目标；日志值全部 detach，杜绝监控分项二次加入反向传播。"""
from __future__ import annotations

from typing import Any
import torch
from torch import nn
from torch.nn import functional as F

from basics.config import Config
from basics.controls import CATEGORIES
from basics.masking import supervision_mask, acoustic_supervision_mask


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(value.dtype)
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(value)
    return (value * mask).sum() / mask.sum().clamp_min(1)


def warmup(step: int, start: int, duration: int) -> float:
    if step < start:
        return 0.
    return min(1., (step - start + 1) / max(1, duration))


class NativeObjective(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config

    def forward(self, output: dict[str, Any], batch: dict[str, torch.Tensor], step: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        config = self.config.loss
        valid = supervision_mask(batch)
        acoustic_valid = acoustic_supervision_mask(batch)
        # 休止已硬截断 F0。清浊分类集中在仍由网络决定的非休止帧，
        # 包括清辅音。Mel/Flow 仍获得休止中的呼吸与瞬态目标。
        voicing_valid = valid & ~batch['note_rest']
        prior, posterior = output['prior'], output['posterior']
        target = (batch['mel'].float() - self.config.model.mel_mean) / self.config.model.mel_std
        raw: dict[str, torch.Tensor] = {}
        for name, render in [('prior', prior), ('posterior', posterior)]:
            raw[f'{name}_mel'] = masked_mean((render['normalized_mel'].float() - target).abs(), acoustic_valid)
            # 音高误差在真实有声、非休止的帧上比较，清音不伪造 F0 目标。
            cents_target = 1200 * torch.log2(batch['f0'].float().clamp_min(1) / 440.) - (batch['note_midi'].float() - 69) * 100
            pitched = valid & batch['voiced'] & ~batch['note_rest']
            raw[f'{name}_pitch'] = masked_mean(F.smooth_l1_loss(render['pitch_cents'].float() / 100,
                                                               cents_target / 100, reduction='none'), pitched)
            raw[f'{name}_voicing'] = masked_mean(F.binary_cross_entropy_with_logits(render['voiced_logits'].float(),
                                                               batch['voiced'].float(), reduction='none'), voicing_valid)
            # 留出评估必须看先验和后验各自的音准/清浊，不能仅以总 loss 代替。
            raw[f'{name}_cents_mae'] = masked_mean((render['pitch_cents'].float() - cents_target).abs(), pitched)
            raw[f'{name}_vuv_error'] = masked_mean((render['voiced'] != batch['voiced']).float(), valid)
        token_mask = batch.get('token_mask', batch['tokens'] != 0)
        raw['duration'] = masked_mean((output['log_duration'].float() - torch.log1p(batch['token_durations'].float())).square(), token_mask)
        q, p = output['state_posterior'], output['state_prior']
        mean_q, mean_p = q['mean'].float(), p['mean'].float()
        log_q, log_p = q['logstd'].float(), p['logstd'].float()
        gaussian = log_p - log_q + .5 * (torch.exp(2 * (log_q - log_p)) +
                    (mean_q - mean_p).square() * torch.exp(-2 * log_p) - 1)
        # free nats 按维度施加，避免早期把所有音频反演信息立即压掉。
        raw['kl_continuous'] = masked_mean((gaussian - config.kl_free_nats).clamp_min(0), valid)
        # 四条声区是独立潜在操作轴，一致性比较事件及补事件，不伪造生理真值。
        from modules.neural.registration_objective import bernoulli_kl_logits
        independent = bernoulli_kl_logits(q['registration_logits'], p['registration_logits'])
        raw['kl_registration_independent'] = masked_mean(independent, valid)
        qlog = q['onset_logits'].float().log_softmax(-1)
        plog = p['onset_logits'].float().log_softmax(-1)
        category_kl = masked_mean((qlog.exp() * (qlog - plog)).sum(-1), valid)
        category_kl = category_kl + masked_mean(independent.sum(-1), valid)
        raw['kl_categorical'] = category_kl
        # 平滑有界中心轨迹；独立采样噪声不代表发声动作。
        adjacent = valid[:, 1:] & valid[:, :-1]
        raw['state_smoothness'] = .5 * (masked_mean(mean_p.tanh().diff(dim=1).square(), adjacent) +
                                         masked_mean(mean_q.tanh().diff(dim=1).square(), adjacent))
        raw['flow'] = output['flow_loss']
        kl_scale = config.kl * warmup(step, 0, config.kl_warmup_steps)
        flow_scale = config.flow * warmup(step, config.flow_start_step, config.flow_warmup_steps)
        # 两条合成路径共享发声器。标量损失只由这条公式构成。
        total = (config.posterior_mel * raw['posterior_mel'] + config.prior_mel * raw['prior_mel'] +
                 .5 * config.pitch * (raw['prior_pitch'] + raw['posterior_pitch']) +
                 .5 * config.voicing * (raw['prior_voicing'] + raw['posterior_voicing']) +
                 config.duration * raw['duration'] + kl_scale * (raw['kl_continuous'] + raw['kl_categorical']) +
                 config.state_smoothness * raw['state_smoothness'] + flow_scale * raw['flow'])
        metrics = {key: value.detach() for key, value in raw.items()}
        metrics.update(total=total.detach(), kl_weight=total.new_tensor(kl_scale),
                       flow_weight=total.new_tensor(flow_scale),
                       voicing_supervised_frames=voicing_valid.sum().detach(),
                       supervised_frames=valid.sum().detach(),
                       acoustic_supervised_frames=acoustic_valid.sum().detach(),
                       score_rest_voiced_frames=(batch['frame_mask'] & batch['note_rest'] & batch['voiced']).sum().detach())
        return total, metrics
