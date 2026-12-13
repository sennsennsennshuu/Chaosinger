"""v3整句SDPA、深度残差缩放、零起点FiLM和逐层线性DropPath。

音素、状态、发声器和Flow使用同一种真实序列模块及显式FFN倍率；
所有参数都服务于实际前向，不以隐藏降规格或挂接闲置参数调整规模。
"""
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
        # 导出仍使用原有 FP32 归约与显式回转，保持已验收的 ONNX 数学路径。
        if torch.onnx.is_in_onnx_export():
            scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
            return (x.float() * scale).to(x.dtype) * self.weight.to(x.dtype)
        # CUDA 自动混精会把 rms_norm 的输入和增益重新提升到 FP32，即使二者
        # 都已是半精度。只在本次归一化中关闭自动转换，保留原生算子内部的
        # 高精度归约，并让输出和反向传播遵循输入精度；后续投影仍沿用外层策略。
        if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16) and torch.is_autocast_enabled():
            with torch.autocast('cuda', enabled=False):
                return F.rms_norm(x, (self.weight.shape[0],), self.weight.to(x.dtype), 1e-6)
        return F.rms_norm(x, (self.weight.shape[0],), self.weight.to(x.dtype), 1e-6)


class DropPath(nn.Module):
    """逐样本随机深度；只缩放真实残差，推理/ONNX中完全关闭。"""
    def __init__(self, probability: float = 0.):
        super().__init__()
        if not 0. <= probability < 1.:
            raise ValueError('DropPath概率必须位于[0,1)')
        self.probability = float(probability)

    @property
    def drop_prob(self):
        return self.probability

    def forward(self, x):
        if not self.training or self.probability == 0. or torch.onnx.is_in_onnx_export():
            return x
        keep = 1. - self.probability
        gate = (torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), device=x.device) < keep).to(x.dtype)
        return x * gate / keep


class RotaryAttention(nn.Module):
    """每个有效query读取全部有效key，不使用窗口或注意力近似。"""
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        if width % heads or (width // heads) % 2:
            raise ValueError('隐藏宽度必须整除头数，且RoPE每头维数必须为偶数')
        self.heads, self.head_dim, self.dropout = heads, width // heads, dropout
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        inv = 10000 ** (-torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        self.register_buffer('inv_frequency', inv, persistent=False)
        # 运行时表不注册为参数或持久 buffer，严格续训的 state_dict 键名完全不变。
        self._rope_cache = {}

    def _apply(self, fn, recurse=True):
        # 模型迁移设备/精度后释放旧表，也避免 inv_frequency 转换后复用过期数值。
        result = super()._apply(fn, recurse=recurse)
        self._rope_cache.clear()
        return result

    def _rotary_tables(self, x):
        """动态图只计算当前长度；普通训练按设备、精度复用并成倍扩长。"""
        length = x.shape[-2]
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            # 不向编译图写入含符号长度的 Python 字典；ONNX 保持动态位置原公式。
            pos = torch.arange(length, device=x.device, dtype=torch.float32)
            angle = pos[:, None] * self.inv_frequency[None, :]
            return angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        key = (x.device, x.dtype)
        tables = self._rope_cache.get(key)
        if tables is None or tables[0].shape[0] < length:
            capacity = length if tables is None else max(length, 2 * tables[0].shape[0])
            # 推理预热生成的表以后也可能参与反向，不能缓存 inference tensor。
            with torch.inference_mode(False), torch.no_grad():
                pos = torch.arange(capacity, device=x.device, dtype=torch.float32)
                angle = pos[:, None] * self.inv_frequency[None, :]
                tables = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
            self._rope_cache[key] = tables
        return tables[0][:length], tables[1][:length]

    def _rotate(self, x):
        cosine, sine = self._rotary_tables(x)
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * cosine - b * sine, a * sine + b * cosine), -1).flatten(-2)

    def forward(self, x, mask):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        result = F.scaled_dot_product_attention(self._rotate(q), self._rotate(k), v,
            attn_mask=mask[:, None, None, :], dropout_p=self.dropout if self.training else 0.)
        return apply_mask(self.output(result.transpose(1, 2).reshape(batch, length, width)), mask)


class SwiGLU(nn.Module):
    def __init__(self, width, multiplier, dropout):
        super().__init__()
        self.expand = nn.Linear(width, width * multiplier * 2)
        self.project = nn.Linear(width * multiplier, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate, value = self.expand(x).chunk(2, -1)
        return self.project(self.dropout(F.silu(gate) * value))


class SequenceBlock(nn.Module):
    """Macaron序列单元；四个真实残差投影统一按全模型深度缩放。"""
    def __init__(self, width, heads, multiplier, kernel, dropout, condition_dim=0,
                 *, total_layers=1, drop_path_rate=0.):
        super().__init__()
        if kernel < 1 or kernel % 2 != 1 or total_layers < 1:
            raise ValueError('卷积核必须为正奇数，全模型层数必须为正整数')
        self.norm_ff1, self.norm_attn, self.norm_conv, self.norm_ff2 = (RMSNorm(width) for _ in range(4))
        self.ff1, self.ff2 = SwiGLU(width, multiplier, dropout), SwiGLU(width, multiplier, dropout)
        self.attention = RotaryAttention(width, heads, dropout)
        self.conv_in = nn.Linear(width, 2 * width)
        self.depthwise = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width)
        self.conv_out = nn.Linear(width, width)
        self.norm_out = RMSNorm(width)
        self.drop = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path_rate)
        self.modulation = nn.Linear(condition_dim, 2 * width) if condition_dim else None
        self.residual_init_scale = 1. / math.sqrt(2. * total_layers)
        with torch.no_grad():
            for projection in (self.ff1.project, self.attention.output, self.conv_out, self.ff2.project):
                projection.weight.mul_(self.residual_init_scale)
                if projection.bias is not None:
                    projection.bias.zero_()
            if self.modulation is not None:
                self.modulation.weight.zero_()
                self.modulation.bias.zero_()

    def forward(self, x, mask, condition=None):
        x = apply_mask(x, mask)
        if self.modulation is not None:
            if condition is None:
                raise ValueError('条件序列层必须收到完整v3物理状态')
            scale, shift = self.modulation(condition.to(x.dtype)).chunk(2, -1)
            x = apply_mask(x * (1. + .25 * torch.tanh(scale)) + .25 * torch.tanh(shift), mask)
        x = apply_mask(x + .5 * self.drop_path(self.drop(self.ff1(self.norm_ff1(x)))), mask)
        x = apply_mask(x + self.drop_path(self.drop(self.attention(self.norm_attn(x), mask))), mask)
        a, gate = self.conv_in(self.norm_conv(x)).chunk(2, -1)
        # 在卷积之前清除padding处线性偏置，阻止它沿时间卷积漏回有效帧。
        conv = apply_mask(a * gate.sigmoid(), mask).transpose(1, 2)
        conv = self.depthwise(conv).transpose(1, 2)
        x = apply_mask(x + self.drop_path(self.drop(self.conv_out(F.silu(conv)))), mask)
        x = apply_mask(x + .5 * self.drop_path(self.drop(self.ff2(self.norm_ff2(x)))), mask)
        return apply_mask(self.norm_out(x), mask)


def gradient_checkpointing_mode(config):
    """布尔模式保持兼容；禁止把 flow_only 或拼写错误隐式转换为 True。"""
    mode = config.gradient_checkpointing
    if type(mode) is bool or (isinstance(mode, str) and mode == 'flow_only'):
        return mode
    raise ValueError('gradient_checkpointing 必须为 true、false 或 flow_only')


class SequenceStack(nn.Module):
    def __init__(self, config, layers, condition_dim=0, *, layer_offset=0,
                 total_layers=None, ffn_multiplier=None):
        super().__init__()
        total = total_layers or sum(getattr(config, name, 0) for name in
            ('encoder_layers', 'state_layers', 'phonator_layers', 'flow_layers'))
        total = max(total, layers, 1)
        # flow_only 的重算边界由 Flow 积分管理，encoder/state/phonator 均不重算。
        self.use_checkpoint = gradient_checkpointing_mode(config) is True
        maximum = float(getattr(config, 'drop_path_rate', .10))
        multiplier = config.ffn_multiplier if ffn_multiplier is None else ffn_multiplier
        self.layers = nn.ModuleList(SequenceBlock(config.hidden_size, config.num_heads,
            multiplier, config.kernel_size, config.dropout, condition_dim,
            total_layers=total, drop_path_rate=maximum * (layer_offset + index) / max(total - 1, 1))
            for index in range(layers))

    def forward(self, x, mask, condition=None, *, checkpoint_layers=None):
        # 积分整步已经 checkpoint 时显式关闭内层重算，避免嵌套保存/重复重算。
        enabled = self.use_checkpoint if checkpoint_layers is None else checkpoint_layers
        for layer in self.layers:
            if (self.training and enabled and torch.is_grad_enabled()
                    and not torch.onnx.is_in_onnx_export()):
                x = checkpoint(layer, x, mask, condition, use_reentrant=False)
            else:
                x = layer(x, mask, condition)
        return x


def pool_sequence(x, mask, stride):
    """固定原始时间坐标池化，padding不参与平均。"""
    weight = mask[:, None, :].to(x.dtype)
    numerator = F.avg_pool1d(apply_mask(x, mask).transpose(1, 2), stride, stride, ceil_mode=True)
    denominator = F.avg_pool1d(weight, stride, stride, ceil_mode=True)
    return (numerator / denominator.clamp_min(1e-6)).transpose(1, 2), denominator.squeeze(1) > 0


def expand_sequence(x, pooled_mask, frames, stride):
    """按固定stride恢复，不由同批更长样本改变短句的真实时间尺度。"""
    positions = torch.arange(x.shape[1], device=x.device)[None]
    last = (positions * pooled_mask.long()).amax(1)
    tail = x.gather(1, last[:, None, None].expand(-1, 1, x.shape[-1]))
    filled = torch.where((positions > last[:, None]).unsqueeze(-1), tail, x)
    return F.interpolate(filled.transpose(1, 2), scale_factor=stride,
                         mode='linear', align_corners=False).transpose(1, 2)[:, :frames]


def lowpass_sequence(x, mask, stride):
    pooled, valid = pool_sequence(x, mask, stride)
    return apply_mask(expand_sequence(pooled, valid, x.shape[1], stride), mask)


def control_envelope(x, mask, stride):
    """有声观察存在空洞时不暂停物理时钟；该函数不制造监督标签。"""
    positions = torch.arange(x.shape[1], device=x.device)[None].expand_as(mask)
    known = torch.where(mask, positions, -1)
    previous = torch.cummax(known, 1).values
    first = mask.long().argmax(1, keepdim=True)
    indices = torch.where(previous < 0, first, previous)
    filled = x.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    pooled, valid = pool_sequence(filled, positions <= known.amax(1, keepdim=True), stride)
    return expand_sequence(pooled, valid, x.shape[1], stride)


def cycle_envelope(extent, phase):
    cycle = torch.floor(phase.float() / (2. * math.pi))
    starts = torch.cat((torch.ones_like(cycle[:, :1], dtype=torch.bool), cycle[:, 1:] != cycle[:, :-1]), 1)
    positions = torch.arange(phase.shape[1], device=phase.device)[None].expand_as(cycle)
    anchors = torch.cummax(torch.where(starts, positions, 0), 1).values.long()
    return extent.gather(1, anchors.unsqueeze(-1))


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer('frequency', torch.exp(torch.linspace(0, math.log(1000), width // 2)), persistent=False)
        self.project = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, time):
        angle = time.float()[:, None] * self.frequency[None]
        return self.project(torch.cat((angle.sin(), angle.cos()), -1).to(self.project[0].weight.dtype))
