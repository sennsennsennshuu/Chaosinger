"""以稳定声道传递函数塑造抗混叠声门激励的并行声学支路。"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SourceFilter(nn.Module):
    """可版本化的声门辅助：旧版波形支路与新版 PC-NSF 内部激励补充。"""

    def __init__(self, sample_rate: int, hop: int, *, revision: int = 0):
        super().__init__()
        self.sample_rate, self.hop = sample_rate, hop
        self.revision = revision
        self.register_buffer('harmonics', torch.arange(1, 17, dtype=torch.float32), persistent=False)
        offset = torch.arange(hop, dtype=torch.float32)
        self.register_buffer('sample_offset', offset, persistent=False)
        self.register_buffer('formant_low', torch.tensor([250., 760., 1850.]), persistent=False)
        self.register_buffer('formant_high', torch.tensor([950., 2550., 3550.]), persistent=False)

    def forward(self, parameters, f0, voiced, mask):
        parameters = parameters.float()
        f0 = torch.where(voiced & mask, f0.float(), 0.)
        if self.revision == 2:
            raise ValueError('声门 revision 2 是 PC-NSF 内部激励补充，请使用 render_acoustic_waveform')
        if self.revision == 1:
            return self._render_glottal_flow(parameters, f0, voiced & mask)
        # 周期脉冲采用开商控制的低通谐波包络。开商在此是模型激励形状，
        # 不等于主分析图估计的 EGG 接触商。
        openness = .25 + .5 * parameters[..., :1].sigmoid()
        formants = self.formant_low + (self.formant_high - self.formant_low) * parameters[..., 1:4].sigmoid()
        bandwidths = 65. + 285. * parameters[..., 4:7].sigmoid()
        gain = .12 * parameters[..., 7:8].sigmoid()
        frequency = (f0[..., None] * self.harmonics).clamp_max(self.sample_rate / 2.)
        omega = (2. * math.pi / self.sample_rate) * frequency[..., None]
        poles = (2. * math.pi / self.sample_rate) * formants[:, :, None, :]
        radius = torch.exp((-math.pi / self.sample_rate) * bandwidths[:, :, None, :])
        # H(z)=(1-r²)/(1-2r cos(ω0)z^-1+r²z^-2)。以实虚展开求模，
        # 入极点半径由正带宽保证小于 1，全序列无需递归或逐步依赖 CPU。
        cosine, sine = omega.cos(), omega.sin()
        ar = 2. * radius * poles.cos()
        radius2 = radius.square()
        real = 1. - ar * cosine + radius2 * (2. * cosine.square() - 1.)
        imag = ar * sine - radius2 * 2. * sine * cosine
        resonances = (1. - radius2) * torch.rsqrt((real.square() + imag.square()).clamp_min(1e-6))
        response = (resonances / (1. + resonances)).mean(dim=-1)
        angle = math.pi * self.harmonics * openness
        envelope = angle.sin().abs() / angle.clamp_min(.001) / self.harmonics
        alias_mask = (f0[..., None] * self.harmonics < self.sample_rate / 2.) & (f0[..., None] > 0.)
        amplitude = gain * envelope * response * alias_mask
        # 两端幅度在相邻帧间线性插值，避免帧边界瞬态。连续相位用双精度累积。
        advance = f0.double() * (self.hop / self.sample_rate)
        start = F.pad(advance.cumsum(dim=1)[:, :-1], (1, 0)).remainder(1.).float()
        phase = start[..., None] + f0[..., None] * (self.sample_offset / self.sample_rate)
        next_amplitude = torch.cat((amplitude[:, 1:], amplitude[:, -1:]), dim=1)
        alpha = self.sample_offset / self.hop
        amplitudes = torch.lerp(amplitude[..., None], next_amplitude[..., None], alpha)
        tones = (2. * math.pi * self.harmonics[None, None, :, None] * phase[:, :, None, :]).sin()
        voiced_samples = (voiced & mask).unsqueeze(-1)
        return ((tones * amplitudes).sum(dim=2) * voiced_samples).flatten(1)


    def _glottal_coefficients(self, parameters, f0, active, sample_rate):
        """返回声门流导数及共振的复系数；采样网格由实际使用者指定。

        revision 1 仍传入原输出采样率，逐项保留旧方程的运算顺序。
        revision 2 只抽取内部网格可用的谐波，不把全带波形直接降采样。
        缓冲区按参数设备读取，使 CPU 试听无需复制整套 Acoustic 模型。
        """
        # u(φ)=A sin²(πφ/q)，0≤φ<q，其余相位闭合。q 是渲染参数，
        # 与 EGG 35% 接触商的观测量不同。以下直接积分该脉冲的 Fourier 系数。
        opening = .25 + .5 * parameters[..., :1].sigmoid()
        low, high = self.formant_low.to(parameters), self.formant_high.to(parameters)
        formants = low + (high - low) * parameters[..., 1:4].sigmoid()
        bandwidths = 65. + 285. * parameters[..., 4:7].sigmoid()
        gain = .035 * parameters[..., 7:8].sigmoid()
        harmonics = self.harmonics.to(parameters)
        x = opening * harmonics
        # sinc 展开对应 sin² 窗；用可去奇点的实值形式，q*k=1 处也可微。
        def sinc(value):
            angle = math.pi * value
            near = angle.abs() < 1e-3
            safe = torch.where(near, torch.ones_like(angle), angle)
            # 用普通 ONNX 算子和泰勒展开显式实现，导出与 Torch 共用函数。
            return torch.where(near, 1. - angle.square() / 6., angle.sin() / safe)

        area = opening * (.5 * sinc(x) + .25 * (sinc(x - 1.) + sinc(x + 1.)))
        lag = math.pi * x
        # 采用归一化相位导数表示简化唇端辐射；没有假设传感器提供声门流真值。
        derivative = (4. * math.pi) * harmonics * area * gain
        excitation_real = derivative * lag.sin()
        excitation_imag = derivative * lag.cos()

        angular = (2. * math.pi / sample_rate) * (f0[..., None] * harmonics).clamp_max(sample_rate / 2.)
        cosine, sine = angular.cos()[..., None], angular.sin()[..., None]
        resonant = formants[:, :, None, :] * (2. * math.pi / sample_rate)
        radius = torch.exp(bandwidths[:, :, None, :] * (-math.pi / sample_rate))
        # H(z)=(1-r)²/(1-2r cos(ω0)z^-1+r²z^-2)。保留复响应的相位，
        # 极点半径由正带宽约束在 (0,1)，并行求值不缩短乐句上下文。
        r2 = radius.square()
        pole = 2. * radius * resonant.cos()
        real = 1. - pole * cosine + r2 * (2. * cosine.square() - 1.)
        imag = pole * sine - r2 * 2. * sine * cosine
        normalizer = (1. - radius).square() / (real.square() + imag.square()).clamp_min(1e-10)
        transfer_real = .2 + .8 * (normalizer * real).mean(dim=-1)
        transfer_imag = -.8 * (normalizer * imag).mean(dim=-1)
        supported = (f0[..., None] * harmonics < sample_rate / 2.) & active[..., None]
        coefficient_real = (excitation_real * transfer_real - excitation_imag * transfer_imag) * supported
        coefficient_imag = (excitation_real * transfer_imag + excitation_imag * transfer_real) * supported
        return coefficient_real, coefficient_imag, supported

    def render_residual(self, parameters, f0, voiced, mask, phase, *, source_hop, source_sample_rate):
        """在主声码器已经积分的相位上生成小幅、中立为零的补充。

        phase 来自 PC-NSF 的 source_phase，而非本支路独立积分。补充在
        内部 Nyquist 的 85% 至 95% 之间渐消，并按当前帧和下一帧的较高
        F0 留出滑音裕量。复系数 L1 预算保证每个样本的补充绝对值不大于
        0.05，相对于原 miniNSF 振幅为 1 的正弦限制为 5%。这不是声压单位。
        """
        if self.revision != 2:
            raise ValueError('只有声门 revision 2 使用 PC-NSF 内部激励补充')
        parameters = parameters.float()
        active = voiced & mask
        # 共振按原物理频率求值；不能把高于内部 Nyquist 的 F3 极点折返
        # 到低频。只有振荡和限带采用内部网格，滤波响应仍用输出采样率。
        real, imag, _ = self._glottal_coefficients(parameters, f0, active, self.sample_rate)
        neutral_real, neutral_imag, _ = self._glottal_coefficients(
            torch.zeros_like(parameters), f0, active, self.sample_rate)
        real, imag = real - neutral_real, imag - neutral_imag
        # 使用实际相位的同一 F0；清音仅关闭补充，不改写主声码器的时钟。
        following_f0 = torch.cat((f0[:, 1:], f0[:, -1:]), dim=1)
        frequency = torch.maximum(f0, following_f0)[..., None] * self.harmonics.to(parameters)
        nyquist = source_sample_rate / 2.
        taper = ((.95 * nyquist - frequency) / (.10 * nyquist)).clamp(0., 1.) * active[..., None]
        real, imag = real * taper, imag * taper
        budget = .05
        scale = budget / (real.abs() + imag.abs()).sum(-1, keepdim=True).clamp_min(budget)
        real, imag = real * scale, imag * scale
        alpha = torch.arange(source_hop, device=parameters.device, dtype=torch.float32) / source_hop

        def interpolate(coefficient):
            following = torch.cat((coefficient[:, 1:], coefficient[:, -1:]), dim=1)
            # 下一帧的合法谐波不能重新引入当前扫频区间已被限带的分量。
            return torch.lerp(coefficient[..., None], following[..., None], alpha) * (taper > 0)[..., None]

        cosine, sine = self._harmonic_basis(phase, f0.shape, source_hop, parameters)
        residual = (cosine * interpolate(real) - sine * interpolate(imag)).sum(dim=2)
        return (residual * active[..., None]).flatten(1).float()

    def _harmonic_basis(self, phase, shape, source_hop, parameters):
        """原双精度逐谐波基底；隔离执行优化只替换该纯数学边界。"""
        angles = (2. * math.pi) * phase.reshape(*shape, source_hop)[:, :, None, :] * (
            self.harmonics.to(parameters)[None, None, :, None])
        return angles.cos(), angles.sin()

    def _render_glottal_flow(self, parameters, f0, active):
        coefficient_real, coefficient_imag, supported = self._glottal_coefficients(
            parameters, f0, active, self.sample_rate)
        harmonics = self.harmonics

        # 相位先积分基频再乘谐波序号，未改变输入清浊或频率。
        advance = f0.double() * (self.hop / self.sample_rate)
        start = F.pad(advance.cumsum(dim=1)[:, :-1], (1, 0)).remainder(1.).float()
        phase = start[..., None] + f0[..., None] * (self.sample_offset / self.sample_rate)
        angles = ((2. * math.pi) * harmonics[None, None, :, None]) * phase[:, :, None, :]
        alpha = self.sample_offset / self.hop

        def interpolate(coefficient):
            following = torch.cat((coefficient[:, 1:], coefficient[:, -1:]), dim=1)
            # 当前帧越过 Nyquist 的谐波不能由下一帧插值重新引入。
            return torch.lerp(coefficient[..., None], following[..., None], alpha) * supported[..., None]

        response = angles.cos() * interpolate(coefficient_real) - angles.sin() * interpolate(coefficient_imag)
        return response.sum(dim=2).flatten(1)


def waveform_objective(predicted: torch.Tensor, target: torch.Tensor, frame_mask: torch.Tensor,
                       hop: int, *, reduction: str = 'mean') -> torch.Tensor:
    """对同一真实样本区间做多分辨率谱距离，兼顾清辅音及低阶谐波。

    歌声相位偏置不可从音符唯一确定，样本域目标不直接强行对齐声门相位。
    窗口只要跨入 padding 或未知时间段就退出监督，从而避免边界污染。
    每句独立归一化，批量计算时仍保持逐句等权；none 返回逐句损失。
    """
    if reduction not in ('mean', 'none'):
        raise ValueError('波形损失 reduction 必须为 mean 或 none')
    mask = frame_mask.repeat_interleave(hop, dim=1)
    if predicted.shape != target.shape or target.shape != mask.shape:
        raise ValueError('样本域目标的波形与掩码不等长')
    with torch.autocast(device_type=predicted.device.type, enabled=False):
        predicted, target = predicted.float(), target.float()
        terms = []
        for size in (256, 512, 1024):
            step = size // 4
            pad = size // 2
            visible = F.pad(mask, (pad, pad)).unfold(1, size, step).all(dim=-1)
            window = torch.hann_window(size, device=predicted.device)
            p = torch.stft(F.pad(predicted, (pad, pad)), size, step, window=window,
                           center=False, return_complex=True).abs()
            y = torch.stft(F.pad(target, (pad, pad)), size, step, window=window,
                           center=False, return_complex=True).abs()
            # log1p 表达近静音窗的绝对变化，线性项保留 SNR 和能量误差。
            w = visible[:, None, :]
            # 不跨 batch 轴归一化：有效窗较多或音量较大的句子不能抢占权重。
            axes = (1, 2)
            log_error = ((torch.log1p(p) - torch.log1p(y)).abs() * w).sum(axes)
            spectral_error = ((p - y).abs() * w).sum(axes) / (y * w).sum(axes).clamp_min(1.)
            terms.append(log_error / (w.sum(axes) * p.shape[1]).clamp_min(1) + .25 * spectral_error)
    result = sum(terms) / len(terms)
    return result if reduction == 'none' else result.mean()
