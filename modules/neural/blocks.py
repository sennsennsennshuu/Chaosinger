"""完整双向注意力与时间卷积。帧掩码同时约束注意力、卷积和残差。"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def apply_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return x * mask.unsqueeze(-1).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 半精度平方容易溢出，归一化统计始终在 float32 中计算。
        scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return (x.float() * scale).to(x.dtype) * self.weight.to(x.dtype)


class RotaryAttention(nn.Module):
    """仅屏蔽无效 key，所有有效 query 读取整句；没有局部窗口或注意力替代。"""
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, width // heads, dropout
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        inv = 10000 ** (-torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        self.register_buffer('inv_frequency', inv, persistent=False)

    def _rotate(self, x: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)
        angle = pos[:, None] * self.inv_frequency[None, :]
        cosine, sine = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * cosine - b * sine, a * sine + b * cosine), dim=-1).flatten(-2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self._rotate(q), self._rotate(k)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :],
                                               dropout_p=self.dropout if self.training else 0.)
        return apply_mask(self.output(result.transpose(1, 2).reshape(batch, length, width)), mask)


class SwiGLU(nn.Module):
    def __init__(self, width: int, multiplier: int, dropout: float):
        super().__init__()
        self.expand = nn.Linear(width, width * multiplier * 2)
        self.project = nn.Linear(width * multiplier, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.expand(x).chunk(2, dim=-1)
        return self.project(self.dropout(F.silu(gate) * value))


class SequenceBlock(nn.Module):
    """Conformer 风格的稠密神经单元；具名状态在每一层进行有界 FiLM 调制。"""
    def __init__(self, width: int, heads: int, multiplier: int, kernel: int, dropout: float, condition_dim: int = 0):
        super().__init__()
        self.norm_ff1, self.norm_attn, self.norm_conv, self.norm_ff2 = (RMSNorm(width) for _ in range(4))
        self.ff1, self.ff2 = SwiGLU(width, multiplier, dropout), SwiGLU(width, multiplier, dropout)
        self.attention = RotaryAttention(width, heads, dropout)
        self.conv_in = nn.Linear(width, 2 * width)
        self.depthwise = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width)
        self.conv_out = nn.Linear(width, width)
        self.norm_out = RMSNorm(width)
        self.drop = nn.Dropout(dropout)
        self.modulation = nn.Linear(condition_dim, 2 * width) if condition_dim else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        x = apply_mask(x, mask)
        if self.modulation is not None:
            if condition is None:
                raise ValueError('发声器的每层都必须读取具名声乐状态')
            scale, shift = self.modulation(condition).chunk(2, -1)
            x = apply_mask(x * (1 + .25 * torch.tanh(scale)) + .25 * shift, mask)
        x = apply_mask(x + .5 * self.drop(self.ff1(self.norm_ff1(x))), mask)
        x = apply_mask(x + self.drop(self.attention(self.norm_attn(x), mask)), mask)
        a, gate = self.conv_in(self.norm_conv(x)).chunk(2, -1)
        # 不允许线性层偏置在 padding 帧产生信号后卷积回有效帧。
        conv = apply_mask(a * torch.sigmoid(gate), mask).transpose(1, 2)
        conv = self.depthwise(conv).transpose(1, 2)
        x = apply_mask(x + self.drop(self.conv_out(F.silu(conv))), mask)
        x = apply_mask(x + .5 * self.drop(self.ff2(self.norm_ff2(x))), mask)
        return apply_mask(self.norm_out(x), mask)


class SequenceStack(nn.Module):
    def __init__(self, config, layers: int, condition_dim: int = 0):
        super().__init__()
        self.use_checkpoint = config.gradient_checkpointing
        self.layers = nn.ModuleList(SequenceBlock(config.hidden_size, config.num_heads,
            config.ffn_multiplier, config.kernel_size, config.dropout, condition_dim) for _ in range(layers))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        for layer in self.layers:
            if self.training and self.use_checkpoint and torch.is_grad_enabled():
                x = checkpoint(layer, x, mask, condition, use_reentrant=False)
            else:
                x = layer(x, mask, condition)
        return x


def pool_sequence(x: torch.Tensor, mask: torch.Tensor, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
    """按原帧坐标降采样，padding 不参与平均。"""
    weight = mask[:, None, :].to(x.dtype)
    numerator = F.avg_pool1d((x * mask.unsqueeze(-1)).transpose(1, 2), stride, stride, ceil_mode=True)
    denominator = F.avg_pool1d(weight, stride, stride, ceil_mode=True)
    pooled = (numerator / denominator.clamp_min(1e-6)).transpose(1, 2)
    return pooled, denominator.squeeze(1) > 0


def expand_sequence(x: torch.Tensor, pooled_mask: torch.Tensor, frames: int, stride: int) -> torch.Tensor:
    """固定 stride 的插值不因同 batch 的更长样本而改变时间尺度。"""
    positions = torch.arange(x.shape[1], device=x.device)[None, :]
    last = (positions * pooled_mask.long()).amax(1)
    tail = x.gather(1, last[:, None, None].expand(-1, 1, x.shape[-1]))
    x = torch.where((positions > last[:, None]).unsqueeze(-1), tail, x)
    return F.interpolate(x.transpose(1, 2), scale_factor=stride, mode='linear', align_corners=False).transpose(1, 2)[:, :frames]


def lowpass_sequence(x: torch.Tensor, mask: torch.Tensor, stride: int) -> torch.Tensor:
    pooled, valid = pool_sequence(x, mask, stride)
    return apply_mask(expand_sequence(pooled, valid, x.shape[1], stride), mask)


def control_envelope(x: torch.Tensor, mask: torch.Tensor, stride: int) -> torch.Tensor:
    """慢变声乐包络；内部未知区间保持最近值，时钟不因监督空洞而暂停。

    首部空洞采用第一个已知值，尾部 padding 不参与平均，因而不会被更长的
    batch 样本改变有效部分的时间尺度。mask 只决定有效观察，真实经过的时间保留。
    """
    positions = torch.arange(x.shape[1], device=x.device)[None, :].expand_as(mask)
    known = torch.where(mask, positions, torch.full_like(positions, -1))
    previous = torch.cummax(known, dim=1).values
    first = mask.long().argmax(1, keepdim=True)
    indices = torch.where(previous < 0, first, previous)
    filled = x.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    last = known.amax(1, keepdim=True)
    physical_time = positions <= last
    pooled, pooled_valid = pool_sequence(filled, physical_time, stride)
    return expand_sequence(pooled, pooled_valid, x.shape[1], stride)


def cycle_envelope(extent: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """每个颤音周期只确定一次幅度，低速载波也不能用幅度曲线另造周期。

    索引选择是分段常量；幅度值的 gather 保留真实梯度，速率/相位仍通过正弦
    分支获得连续梯度。第一个不完整周期采用乐句首帧，后续在新周期取慢包络值。
    """
    cycle = torch.floor(phase.float() / (2 * math.pi)).long()
    starts = torch.cat((torch.ones_like(cycle[:, :1], dtype=torch.bool), cycle[:, 1:] != cycle[:, :-1]), dim=1)
    positions = torch.arange(phase.shape[1], device=phase.device)[None, :].expand_as(cycle)
    anchors = torch.cummax(torch.where(starts, positions, torch.zeros_like(positions)), dim=1).values
    return extent.gather(1, anchors.unsqueeze(-1))


class TimeEmbedding(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.register_buffer('frequency', torch.exp(torch.linspace(0, math.log(1000), width // 2)), persistent=False)
        self.project = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        angle = time.float()[:, None] * self.frequency[None, :]
        return self.project(torch.cat((angle.sin(), angle.cos()), -1).to(self.project[0].weight.dtype))
