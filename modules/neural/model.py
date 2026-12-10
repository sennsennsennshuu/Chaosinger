"""v3可监督物理读出和条件Flow；不保留旧统一模型或隐含状态分支。"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from basics.contract import STATE_DIM
from modules.neural.blocks import (SequenceStack, TimeEmbedding, apply_mask,
                                    expand_sequence, gradient_checkpointing_mode, pool_sequence)
from modules.optimizer import AdamWLinear


def model_depth(config):
    """两端同样按全部真实序列层安排残差缩放与随机深度。"""
    return sum(getattr(config, name) for name in
               ('encoder_layers', 'state_layers', 'phonator_layers', 'flow_layers'))


class StateHead(nn.Module):
    """只预测有监督物理项；不创建无标签的高斯潜变量或主观控制头。"""
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.stride = config.state_stride
        self.sequence = SequenceStack(config, config.state_layers,
            layer_offset=config.encoder_layers, total_layers=model_depth(config))
        self.pitch = AdamWLinear(width, 2)
        self.voicing = AdamWLinear(width, 2)
        self.periodicity = AdamWLinear(width, 1)
        self.vibrato = AdamWLinear(width, 2)
        self.phase = AdamWLinear(width, 1)
        self.egg = AdamWLinear(width, 1)
        # 高频和动态同时读取真实颤音相位/幅度，允许FM、AM及共振峰联动。
        self.hf = AdamWLinear(width + 3, 8)
        self.dynamics = AdamWLinear(width + 3, 3)
        self.onset = AdamWLinear(width, 7)
        self.oral_projection = AdamWLinear(width, 4)
        self.oral_polarity = AdamWLinear(width, 12)
        nn.init.normal_(self.pitch.weight, std=.001)
        nn.init.zeros_(self.pitch.bias)
        nn.init.normal_(self.vibrato.weight, std=.001)
        with torch.no_grad():
            # 可学习的温和初始化，不表示真实录音已有5cents颤音标签。
            self.vibrato.bias[0] = math.log(5.5 / (12. - 5.5))
            self.vibrato.bias[1] = math.log(5. / (200. - 5.))

    def encode(self, content, mask):
        pooled, valid = pool_sequence(content, mask, self.stride)
        return apply_mask(expand_sequence(self.sequence(pooled, valid), valid,
                                           content.shape[1], self.stride), mask)

    def project(self, hidden, mask):
        """同一物理读出用于初步规划及最终细化，不建立第二份潜状态。"""
        return {'hidden': hidden,
                'pitch': self.pitch(hidden).float(),
                'voicing': self.voicing(hidden).float(),
                'periodicity_logits': self.periodicity(hidden).squeeze(-1).float(),
                'vibrato': self.vibrato(hidden).float(),
                'phase_logits': self.phase(hidden).squeeze(-1).float(),
                'egg': self.egg(hidden).squeeze(-1).float(),
                'onset': self.onset(hidden).float(),
                'oral_projection': self.oral_projection(hidden).float(),
                'oral_polarity_logits': self.oral_polarity(hidden).float().reshape(*mask.shape, 4, 3)}

    def forward(self, content, mask):
        return self.project(self.encode(content, mask), mask)


def note_phase_clock(rate_hz, phase_logits, batch, *, seconds_per_frame):
    """复用已验收的源音符时钟；裁剪中段与重复同音事件仍保留原始起拍。

    同一源音符的相位初值由可见片段池化，频率用梯形法积分；先在FP64
    周期坐标拆整数圈，再把圈内相位转FP32，减少长句Torch/ORT偏差。
    不读取GT音高，也不将逐帧自由相位当成颤音频率的旁路。
    """
    mask = batch['frame_mask']
    duration, score_phase = batch['note_duration'].float(), batch['note_phase'].float()
    positions = torch.arange(rate_hz.shape[1], device=rate_hz.device)[None].expand_as(mask)
    source_start = positions.float() * seconds_per_frame - score_phase * duration
    valid = mask & (duration > 0.)
    tolerance = max(1e-5, seconds_per_frame * 1e-3)
    same = (valid[:, 1:] & valid[:, :-1]
        & ((source_start[:, 1:] - source_start[:, :-1]).abs() <= tolerance)
        & ((duration[:, 1:] - duration[:, :-1]).abs() <= tolerance)
        & (batch['note_midi'][:, 1:] == batch['note_midi'][:, :-1])
        & (batch['note_rest'][:, 1:] == batch['note_rest'][:, :-1]))
    starts = valid & torch.cat((torch.ones_like(valid[:, :1]), ~same), 1)
    groups = starts.long().cumsum(1)
    summed = phase_logits.new_zeros((rate_hz.shape[0], rate_hz.shape[1] + 1), dtype=torch.float32)
    summed = summed.scatter_add(1, groups, phase_logits.float() * valid)
    counts = torch.zeros_like(summed).scatter_add(1, groups, valid.float())
    offset = (math.pi * (summed / counts.clamp_min(1.)).tanh()).gather(1, groups)
    anchors = torch.cummax(torch.where(starts, positions, 0), 1).values
    rate = rate_hz.double()
    increments = torch.cat((torch.zeros_like(rate[:, :1]),
        .5 * (rate[:, 1:] + rate[:, :-1]) * seconds_per_frame), 1)
    accumulated = torch.where(starts, 0., increments).cumsum(1)
    elapsed = (score_phase * duration).double().gather(1, anchors)
    turns = accumulated - accumulated.gather(1, anchors) + rate.gather(1, anchors) * elapsed
    turns = turns + offset.double() / (2. * math.pi)
    return ((turns - turns.floor()) * (2. * math.pi)).float() * mask


class ResidualFlow(nn.Module):
    """部署初态一致的全谱条件Reflow；八步终点保留对coarse和主干的梯度。"""
    def __init__(self, config, mel_bins):
        super().__init__()
        width = config.hidden_size
        # 主代理只需传入原配置字段；两种开启模式都以每个 Heun 步为积分重算边界。
        self.use_checkpoint = gradient_checkpointing_mode(config) is not False
        self.t0 = float(config.reflow_t0)
        if not 0. <= self.t0 < 1.:
            raise ValueError('reflow_t0必须位于[0,1)')
        self.input = nn.Linear(mel_bins, width)
        self.coarse = nn.Linear(mel_bins, width)
        self.time = TimeEmbedding(width)
        self.sequence = SequenceStack(config, config.flow_layers, STATE_DIM,
            layer_offset=config.encoder_layers + config.state_layers + config.phonator_layers,
            total_layers=model_depth(config), ffn_multiplier=config.ffn_multiplier)
        self.output = AdamWLinear(width, mel_bins)

    def velocity(self, x, time, hidden, coarse, code, mask, *, checkpoint_layers=None):
        # 单次流匹配损失仍遵守 SequenceStack 的布尔策略；flow_only 不增加无积分重算。
        content = self.input(x) + self.coarse(coarse) + hidden + self.time(time)[:, None]
        sequence = self.sequence(content, mask, code, checkpoint_layers=checkpoint_layers)
        return apply_mask(self.output(sequence), mask)

    def training_loss(self, target, coarse, hidden, code, mask, *, backbone_grad=1., return_components=False):
        """监督时间严格从部署初态t0出发；目标不来自推理不可得的隐含条件。"""
        noise = torch.randn_like(target)
        start = torch.lerp(noise, coarse.detach().float(), self.t0)
        fraction = torch.rand((target.shape[0],), device=target.device)
        time = self.t0 + (1. - self.t0) * fraction
        path = torch.lerp(start, target.float(), fraction[:, None, None])
        expected = (target.float() - start) / (1. - self.t0)
        if backbone_grad != 1.:
            hidden = torch.lerp(hidden.detach(), hidden, backbone_grad)
            code = torch.lerp(code.detach(), code, backbone_grad)
        prediction = self.velocity(path.to(hidden.dtype), time, hidden, coarse.detach(), code, mask)
        error = (prediction.float() - expected).square()
        weight = mask.unsqueeze(-1).to(error.dtype)
        loss = (error * weight).sum() / (mask.sum().clamp_min(1) * error.shape[-1])
        if return_components:
            return {'loss': loss, 'predicted_velocity': prediction,
                    'expected_velocity': expected, 'time': time}
        return loss

    def integrate(self, coarse, hidden, code, mask, noise, steps=8):
        """显式Mel网格噪声的真实Heun终点，训练VJP与ONNX调用同一实现。"""
        if type(steps) is not int or steps < 1:
            raise ValueError('Flow积分步数必须为正整数')
        if noise.shape != coarse.shape:
            raise ValueError('Flow noise必须与归一化Mel同为[B,T,num_mels]')
        current = apply_mask(torch.lerp(noise.to(coarse), coarse, self.t0), mask)
        delta = (1. - self.t0) / steps
        for index in range(steps):
            time = torch.full((current.shape[0],), self.t0 + index * delta,
                              device=current.device, dtype=torch.float32)
            if (self.training and self.use_checkpoint and torch.is_grad_enabled()
                    and not torch.onnx.is_in_onnx_export()):
                # 时间与步长显式传入，反向重算不捕获循环末尾的 index/time。
                current = checkpoint(self._heun_step, current, time, hidden, coarse,
                                     code, mask, delta, use_reentrant=False)
            else:
                current = self._heun_step(current, time, hidden, coarse, code, mask, delta)
        return current

    def _heun_step(self, current, time, hidden, coarse, code, mask, delta):
        """一个完整 Heun 步对应两次速度求值；始终保留 coarse/hidden/code 的梯度。"""
        first = self.velocity(current, time, hidden, coarse, code, mask, checkpoint_layers=False)
        proposal = apply_mask(current + delta * first, mask)
        last = self.velocity(proposal, time + delta, hidden, coarse, code, mask, checkpoint_layers=False)
        return apply_mask(current + .5 * delta * (first + last), mask)

    def endpoint(self, coarse, hidden, code, frame_mask, noise, steps=8):
        """训练波形监督与部署共用的可微八步接口；不包裹no_grad。"""
        return self.integrate(coarse, hidden, code, frame_mask, noise, steps)

    def sample(self, coarse, hidden, code, mask, steps=8, generator=None, *, noise=None):
        """显式noise优先；未提供时仅从调用方指定的生成器抽样，梯度仍完整。"""
        if noise is None:
            noise = torch.randn(coarse.shape, device=coarse.device, dtype=coarse.dtype, generator=generator)
        return self.integrate(coarse, hidden, code, mask, noise, steps)
