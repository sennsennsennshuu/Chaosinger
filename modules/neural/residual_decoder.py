"""冻结 ACO 之上的残差声学解码器。训练、推理共用相同的条件编码和速度参数化。"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


class TemporalBlock(nn.Module):
    """每次卷积前清除补帧，避免不同长度的句子拼批后，尾部静音反向渗入。"""

    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.local = nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation, groups=width)
        self.gate = nn.Linear(width, 3*width)
        self.out = nn.Linear(3*width//2, width)
        nn.init.normal_(self.out.weight, std=.015)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, mask, condition=None):
        y = self.norm(x)
        if condition is not None:
            y = y + condition
        neighbors = self.local((y * mask).transpose(1, 2)).transpose(1, 2)
        p, q = self.gate(y + neighbors).chunk(2, dim=-1)
        return (x + self.out(F.silu(p) * q)) * mask


class ResidualDecoder(nn.Module):
    """将可预测的音色偏差与不可逐点对齐的细节拆开，声码器和 F0 由原模型提供。

    h 为 ACO 的 flow_hidden，identity 必须来自同一个 ACO 的歌手表。
    全过程只接收谱面预测结果；没有参考音频、真实谱或真实音高入口。
    """

    def __init__(self, hidden_size, width=256):
        super().__init__()
        self.hidden_size = hidden_size
        self.width = width
        self.content = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width))
        self.identity = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width))
        self.physics = nn.Linear(32, width)
        self.spectrum = nn.Linear(128, width)
        self.aux = nn.ModuleList(TemporalBlock(width, d) for d in (1, 2, 4, 1))
        self.mean = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128))
        nn.init.zeros_(self.mean[-1].weight)
        nn.init.zeros_(self.mean[-1].bias)
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.noisy = nn.Linear(128, width)
        self.clock = nn.Sequential(nn.Linear(33, width), nn.SiLU(), nn.Linear(width, width))
        self.register_buffer('rate', torch.arange(1, 17, dtype=torch.float32)*math.pi, persistent=False)
        self.net = nn.ModuleList(TemporalBlock(width, d) for d in (1, 2, 4, 1, 2, 1))
        self.final = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128))

    def encode(self, h, coarse, state, identity, mask):
        m = mask[..., None].to(h)
        x = (self.content(h) + self.identity(identity)[:, None] + self.physics(state) +
             self.spectrum(coarse)) * m
        for layer in self.aux:
            x = layer(x, m)
        # 以自然对数振幅为单位，和原声码器的输入尺度一致。
        return self.mean(x).float()*m, self.project(x)*m

    def velocity(self, z, time, context, mask):
        """单位方差旋转路径的切向量。零预测对应保留方差，不能靠缩小整个残差压低误差。"""
        t = time.reshape(-1, 1).float()
        phase = self.rate * t
        emb = self.clock(torch.cat((phase.sin(), phase.cos(), t), dim=-1))[:, None]
        m = mask[..., None].to(context)
        x = self.noisy(z) * m
        for layer in self.net:
            x = layer(x, m, context + emb)
        return self.final(x).float()*m

    def generate(self, h, coarse, state, identity, mask, noise, *, steps=8):
        """每个区间做两个半步旋转；无反向噪声注入，随机性仅由调用方的原始网格提供。"""
        if type(steps) is not int or steps < 1 or noise.shape != coarse.shape:
            raise ValueError('残差生成需要正整数步数以及与粗 Mel 相同形状的噪声')
        change, context = self.encode(h, coarse, state, identity, mask)
        m = mask[..., None].float()
        dt = math.pi / (2 * steps)
        z = noise.float()*m
        for i in range(steps):
            t = z.new_full((z.size(0),), i / steps)
            first = self.velocity(z, t, context, mask)
            mid = math.cos(dt/2)*z + math.sin(dt/2)*first
            slope = self.velocity(mid, t+.5/steps, context, mask)
            # 用中点斜率反推出终值，旋转系数补偿纯一阶欧拉对尾步方差的膨胀。
            z = math.cos(dt/2)*mid + math.sin(dt/2)*slope
        return change, z*m
