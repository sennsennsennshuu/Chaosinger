"""纯 Torch 的唱声时间、跨频带和 1--5 kHz 主体结构候选监督。

这是已有 Mel 预测的轻量辅助目标，不调用声码器、FFT 或任何新模型。
目标只取自自然录音；相关性、变化幅度、主体重建一起比较，不能把压低
噪声或消灭局部方差当作目标。它们只是 logMel 结构代理，不能据此声称
模型已经学到立体感、声乐语义或生理机制。
"""
from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import math
from numbers import Integral, Real

import torch
from torch.nn import functional as F


_WINDOWS = (17, 43)
_LAGS = (1, 2, 4, 8)
# 单位是模型标准化 logMel。默认 mel_std=3 时，对应 0.15 自然对数单位。
# 同一个正地板同时用于预测和 GT；它只稳定统计，不是拟合的噪声下界。
_STD_FLOOR = .05


def _finite_real(value, name):
    """拒绝布尔、字符串、NaN 和无穷配置，避免隐式转换掩盖接线错误。"""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(name + ' 必须为有限实数')
    return float(value)


@lru_cache(maxsize=32)
def _frequency_weights_cpu(num_mels, fmin, fmax):
    """按准备器的 Slaney 三角滤波器中心分箱，缓存小型只读 CPU 常量。

    中心取 num_mels+2 个等 Slaney 刻度点的内部点，与 utils/audio.py
    一致。这里平均的是 logMel 单元，不是先对线性能量求和再取对数；
    因而它是几何平均幅度的包络代理，不冒充校准的频带功率。
    空频带直接省略，不填零伪造观测。各非空频带的权重之和均为 1。
    """
    def hz_to_mel(hz):
        if hz < 1000.:
            return hz / (200. / 3.)
        return 15. + math.log(hz / 1000.) / (math.log(6.4) / 27.)

    points = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), num_mels + 2,
                            dtype=torch.float64)[1:-1]
    centers = torch.where(points < 15., points * (200. / 3.),
                          1000. * torch.exp((points - 15.) * (math.log(6.4) / 27.)))
    edges = (300., 1000., 2500., 5000., 8000., 12000.)
    bands = []
    for index, low in enumerate(edges):
        high = min(edges[index + 1], fmax) if index + 1 < len(edges) else fmax
        selected = (centers >= low) & (centers < high)
        if bool(selected.any()):
            weight = selected.to(torch.float64)
            bands.append(weight / weight.sum())
    midband = ((centers >= 1000.) & (centers < 5000.)).nonzero().flatten()
    if len(bands) < 2 or midband.numel() < 1:
        raise ValueError('Mel 规格须包含至少两个结构频带和 1--5 kHz 主体单元')
    return torch.stack(bands, dim=-1), midband


def _group_mean(values, valid, voiced):
    """同一尺度内先按有声/无声各自平均，再对实际存在的组等权平均。"""
    positive, negative = valid & voiced, valid & ~voiced
    p, n = positive.sum(), negative.sum()
    first = torch.where(positive, values, 0.).sum() / p.clamp_min(1)
    second = torch.where(negative, values, 0.).sum() / n.clamp_min(1)
    groups = (p > 0).to(values.dtype) + (n > 0).to(values.dtype)
    return (first + second) / groups.clamp_min(1)


def _centered(values):
    """先显式去均值再求方差，避免 E[x²]-E[x]² 对平坦目标的相消误差。"""
    mean = values.mean(dim=-1, keepdim=True)
    centered = values - mean
    std = (centered.square().mean(dim=-1) + _STD_FLOOR ** 2).sqrt()
    return centered, std


def _window_terms(current, target, supported, pair_indices):
    """输入 [B, 起点, 频带, 窗长]；只对完整有效窗计算统计。

    相关系数使用 rho=cov/(sqrt(var_x+floor²)*sqrt(var_y+floor²))，
    绝对值不超过 1，零方差附近也有有界导数。相关误差再乘 detached GT
    的 sqrt(std_x*std_y)，将无量纲相关误差换算到标准化 logMel 幅度尺度。
    目标方差越小，相关项越轻；额外幅度误差仍会惩罚凭空制造的起伏。
    """
    selected = supported[..., None, None]
    # 不支持的整窗在去均值、乘法和 sqrt 前清零，避免边界外的 NaN/Inf
    # 进入统计或反传。支持规则不读取预测值，预测不能改变自身入选资格。
    current = torch.where(selected, current, 0.)
    target = torch.where(selected, target, 0.)
    centered_p, std_p = _centered(current)
    centered_g, std_g = _centered(target)
    amplitude = (std_p - std_g).abs().mean(dim=-1)
    envelope = (current - target).abs().mean(dim=(-1, -2))

    lag_errors = []
    for lag in _LAGS:
        # 每个滞后只使用窗内 W-lag 对真实帧；两侧各自去均值，不在时间
        # 两端补零、循环或借用下一音素。这里只循环固定 4 个 lag，不逐帧。
        left_p, left_std_p = _centered(current[..., :-lag])
        right_p, right_std_p = _centered(current[..., lag:])
        left_g, left_std_g = _centered(target[..., :-lag])
        right_g, right_std_g = _centered(target[..., lag:])
        rho_p = (left_p * right_p).mean(-1) / (left_std_p * right_std_p)
        rho_g = (left_g * right_g).mean(-1) / (left_std_g * right_std_g)
        reference_scale = (left_std_g * right_std_g).sqrt()
        lag_errors.append((reference_scale * (rho_p - rho_g).abs()).mean(-1))
    temporal = torch.stack(lag_errors).mean(0) + .5 * amplitude + .25 * envelope

    # 六频带的局部相关矩阵只需小型批量矩阵乘法。去掉对角线和重复的
    # 下三角，防止把恒为自身相关的项目充当有效跨带证据。
    normalized_p = centered_p / std_p.unsqueeze(-1)
    normalized_g = centered_g / std_g.unsqueeze(-1)
    correlations_p = (normalized_p @ normalized_p.transpose(-1, -2)) / current.shape[-1]
    correlations_g = (normalized_g @ normalized_g.transpose(-1, -2)) / target.shape[-1]
    first, second = pair_indices[0], pair_indices[1]
    reference_scale = (std_g[..., first] * std_g[..., second]).sqrt()
    correlation_error = (reference_scale * (
        correlations_p[..., first, second] - correlations_g[..., first, second]).abs()).mean(-1)
    # 相关性对整体缩放不敏感；局部标准差与真实包络误差封住缩放/常量
    # 捷径。包络 L1 也为恰好常量的预测提供非零恢复梯度。
    crossband = correlation_error + .5 * amplitude + .25 * envelope
    return temporal, crossband


def singing_structure_loss(predicted, natural_logmel, acoustic_mask, voiced, mel2ph, *,
                           audio, mel_mean, mel_std):
    """返回唯一带梯度的 loss，以及 detached 分项和真实支持数。

    predicted 是标准化 logMel，natural_logmel 是自然对数录音；均为
    [B,T,M]。acoustic_mask/voiced 是 [B,T] 布尔张量，mel2ph 是同形
    整数张量，正整数才表示可监督音素。audio 读取 num_mels、fmin、
    fmax、sample_rate，不读取检查点或文件路径。GT 全程断开梯度。

    窗口必须每一帧都有效、同一连续正音素和同一观测清浊组。GT 非有限
    整帧排除并切断连续段；不剔除异常预测来改善指标。中频逐单元重建和
    帧内频谱标准差保护也仅在这些完整窗内计量。17/43 帧各自按实际
    有声/无声组归一，再对存在支持的尺度等权平均；没有完整窗时整个
    loss 是有限可微零，绝不对短句补点伪造统计。

    三个分项都是标准化 logMel 幅度尺度：
    temporal = GT 尺度加权的 4 滞后相关 L1 + 0.5*局部 std L1
               + 0.25*频带包络逐帧 L1；
    crossband = GT 尺度加权的非重复跨带相关 L1 + 相同幅度保护；
    midband = 1--5 kHz 逐单元 L1 + 0.5*帧内频谱 std L1。
    loss = (temporal + crossband + midband)/3。调用者用 coarse/Flow
    各自外部权重控制接入；本函数不会执行额外网络或改变既有梯度边界。

    windows_17/windows_43/windows 统计完整窗口位置；temporal_pairs 为
    窗口*频带*4，crossband_pairs 为窗口*K*(K-1)/2，midband_frames 为
    窗口*窗长（重叠帧会重复计数），midband_cells 再乘主体 Mel 数。
    frames 是有效输入帧，supported_frames 才是完整窗口覆盖的去重帧数。
    """
    if (predicted.ndim != 3 or predicted.shape != natural_logmel.shape
            or predicted.shape[0] < 1 or predicted.shape[-1] < 1
            or acoustic_mask.shape != predicted.shape[:2]
            or voiced.shape != acoustic_mask.shape or mel2ph.shape != acoustic_mask.shape):
        raise ValueError('结构目标要求同形 [B,T,Mel] 及对应 [B,T] 掩码/清浊/音素')
    if (acoustic_mask.dtype != torch.bool or voiced.dtype != torch.bool
            or mel2ph.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
        raise ValueError('掩码/清浊必须为布尔张量，mel2ph 必须为整数张量')
    if (not predicted.is_floating_point() or not natural_logmel.is_floating_point()
            or any(value.device != predicted.device
                   for value in (natural_logmel, acoustic_mask, voiced, mel2ph))):
        raise ValueError('预测/参考必须为浮点张量，全部输入必须位于同一设备')
    mel_mean = _finite_real(mel_mean, 'mel_mean')
    mel_std = _finite_real(mel_std, 'mel_std')
    if mel_std <= 0.:
        raise ValueError('mel_std 必须为正')
    if not isinstance(audio, Mapping):
        raise ValueError('audio 必须为包含真实 Mel 规格的映射')
    bins = audio['num_mels']
    fmin, fmax = _finite_real(audio['fmin'], 'fmin'), _finite_real(audio['fmax'], 'fmax')
    sample_rate = _finite_real(audio['sample_rate'], 'sample_rate')
    if (isinstance(bins, bool) or not isinstance(bins, Integral) or bins != predicted.shape[-1]
            or not 0. <= fmin < fmax <= sample_rate / 2.):
        raise ValueError('Mel 维度/频率边界必须与真实 audio 规格一致')

    # 显式关闭外层 autocast，避免小方差相关矩阵在 bf16/float16 中失真。
    # 双精度输入保留双精度，便于 CPU 数值梯度检查；低精度提升至 fp32。
    dtype = torch.float64 if predicted.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=predicted.device.type, enabled=False):
        weights_cpu, mid_indices_cpu = _frequency_weights_cpu(int(bins), fmin, fmax)
        weights = weights_cpu.to(device=predicted.device, dtype=dtype)
        mid_indices = mid_indices_cpu.to(predicted.device)
        with torch.no_grad():
            reference = natural_logmel.detach().to(dtype)
            valid = acoustic_mask.detach() & (mel2ph.detach() > 0) & torch.isfinite(reference).all(-1)
            target = torch.where(valid.unsqueeze(-1), (reference - mel_mean) / mel_std, 0.)
            # 段编号单调递增：即使音素编号在边界后再次相同，也不能用窗首尾
            # 相等来跨过中间的异音素/缺口/清浊翻转。相邻关系检查覆盖所有帧。
            connected = (valid[:, 1:] & valid[:, :-1]
                         & (mel2ph[:, 1:] == mel2ph[:, :-1])
                         & (voiced[:, 1:] == voiced[:, :-1]))
            runs = torch.cat((torch.zeros_like(valid[:, :1], dtype=torch.int64),
                              (~connected).to(torch.int64).cumsum(1)), dim=1)
        with torch.no_grad():
            supports = {}
            for window in _WINDOWS:
                if predicted.shape[1] >= window:
                    positions = predicted.shape[1] - window + 1
                    supports[window] = (valid[:, :positions] & valid[:, window - 1:]
                                        & (runs[:, :positions] == runs[:, window - 1:]))
            # 先求完整短窗的覆盖并集，再计算任何预测统计。43 帧合法窗必被
            # 17 帧合法窗覆盖，故无需重复求并集。这里只扩展布尔覆盖区间，
            # 用差分事件累加，不对音频/频谱做 padding，也不伪造统计样本。
            covered = torch.zeros_like(valid)
            if 17 in supports:
                positions = supports[17].shape[1]
                starts = torch.arange(positions, device=predicted.device).expand(valid.shape[0], -1)
                events = torch.zeros((valid.shape[0], predicted.shape[1] + 1),
                                     dtype=torch.int64, device=predicted.device)
                indicators = supports[17].to(torch.int64)
                events.scatter_add_(1, starts, indicators)
                events.scatter_add_(1, starts + 17, -indicators)
                covered = events[:, :-1].cumsum(1) > 0
        # 支持之外的帧在 abs/sqrt/矩阵乘法之前排除；特别是整句很长但
        # 每段都不足 17 帧时，不能让未使用预测的 NaN 造成反传 NaN。
        current = torch.where(covered.unsqueeze(-1), predicted.to(dtype), 0.)
        target = torch.where(covered.unsqueeze(-1), target, 0.)
        # 即使 T=0 或没有有效窗，零项也连接预测计算图；不让未参与监督的
        # NaN/Inf 经过 sum()*0，先 where 为零再构造可微零。
        zero = torch.where(torch.zeros_like(current, dtype=torch.bool), current, 0.).sum()
        zero_count = valid.sum() * 0
        band_p, band_g = current @ weights, target @ weights
        bands = weights.shape[-1]
        pair_indices = torch.triu_indices(bands, bands, offset=1, device=predicted.device)
        # 主体保留每个 Mel 单元，频带平均无法看见的带内频谱失真仍受监督。
        mid_p, mid_g = current.index_select(-1, mid_indices), target.index_select(-1, mid_indices)
        _, contrast_p = _centered(mid_p)
        _, contrast_g = _centered(mid_g)
        mid_error = ((mid_p - mid_g).abs().mean(-1)
                     + .5 * (contrast_p - contrast_g).abs())
        totals = [zero, zero, zero]
        active_scales = zero_count
        counts = {}
        voiced_windows = zero_count
        unvoiced_windows = zero_count
        midband_frames = zero_count
        for window in _WINDOWS:
            if predicted.shape[1] < window:
                counts[window] = zero_count
                continue
            supported = supports[window]
            group = voiced.detach()[:, :supported.shape[1]]
            count = supported.sum()
            counts[window] = count
            active_scales = active_scales + (count > 0).to(torch.int64)
            voiced_windows = voiced_windows + (supported & group).sum()
            unvoiced_windows = unvoiced_windows + (supported & ~group).sum()
            midband_frames = midband_frames + count * window
            temporal, crossband = _window_terms(band_p.unfold(1, window, 1),
                                                band_g.unfold(1, window, 1),
                                                supported, pair_indices)
            # 无 padding 的平均池化；只有 supported=True 的完整窗口被计入。
            midband = F.avg_pool1d(mid_error.unsqueeze(1), window, stride=1).squeeze(1)
            for index, value in enumerate((temporal, crossband, midband)):
                totals[index] = totals[index] + _group_mean(value, supported, group)
        temporal, crossband, midband = (value / active_scales.clamp_min(1) for value in totals)
        windows = counts[17] + counts[43]
        result = {'loss': (temporal + crossband + midband) / 3.,
                  'temporal': temporal.detach(), 'crossband': crossband.detach(),
                  'midband': midband.detach(), 'windows': windows.detach(),
                  'windows_17': counts[17].detach(), 'windows_43': counts[43].detach(),
                  'temporal_pairs': (windows * bands * len(_LAGS)).detach(),
                  'crossband_pairs': (windows * pair_indices.shape[-1]).detach(),
                  'midband_frames': midband_frames.detach(),
                  'midband_cells': (midband_frames * mid_indices.numel()).detach(),
                  'voiced_windows': voiced_windows.detach(),
                  'unvoiced_windows': unvoiced_windows.detach(),
                  'frames': valid.sum().detach(), 'supported_frames': covered.sum().detach(),
                  'frequency_bands': windows.new_tensor(bands),
                  'midband_bins': windows.new_tensor(mid_indices.numel())}
        return result
