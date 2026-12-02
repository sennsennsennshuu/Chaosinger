"""真实录音高频包络与纹理的补充监督，不以削弱气声作为优化方向。

目标均来自原始自然对数 Mel：高频重建、帧内频谱对比、短时起伏。
最后一项比较局部统计，不强迫生成噪声与原录音逐采样或逐帧同相位。
有声和无声组分别归一，清辅音、呼吸和弱信号仍保留真实录音目标。

这些是频谱代理，不是校准 HNR、气声或生理标签；Mel 分辨率也不能被
宣称为已经逐根恢复高频谐波。是否改善仍须部署音频与独立歌曲验收。
"""
from __future__ import annotations

from functools import lru_cache
import math
from numbers import Real

import torch
from torch.nn import functional as F


@lru_cache(maxsize=32)
def _band_cpu(num_mels, fmin, fmax, cutoff_hz):
    """复用准备器的 Slaney 刻度定义，固定频带不随模型预测变化。"""
    def hz_to_mel(hz):
        return hz / (200. / 3.) if hz < 1000. else 15. + math.log(hz / 1000.) / (math.log(6.4) / 27.)

    points = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), num_mels + 2,
                            dtype=torch.float64)[1:-1]
    hz = torch.where(points < 15., points * (200. / 3.),
                     1000. * torch.exp((points - 15.) * (math.log(6.4) / 27.)))
    band = (hz >= cutoff_hz).float()
    if not bool(band.any()):
        raise ValueError('当前Mel分辨率和频率范围不包含指定高频单元')
    return band


def _group_mean(values, valid, voiced):
    """两种观测清浊分别平均，避免大量元音吞没清辅音/呼吸的贡献。"""
    positive, negative = valid & voiced, valid & ~voiced
    p, n = positive.sum(), negative.sum()
    a = torch.where(positive, values, 0.).sum() / p.clamp_min(1)
    b = torch.where(negative, values, 0.).sum() / n.clamp_min(1)
    return (a + b) / ((p > 0).float() + (n > 0).float()).clamp_min(1.)


def _local_std(values, selected, window):
    """仅用同一清浊组的有效帧计算局部方差，padding/缺口不伪造为零录音。"""
    mask = selected.to(values.dtype).unsqueeze(1)
    series = torch.where(selected.unsqueeze(-1), values, 0.).transpose(1, 2)
    pad = window // 2
    count = F.avg_pool1d(mask, window, stride=1, padding=pad)
    mean = F.avg_pool1d(series, window, stride=1, padding=pad) / count.clamp_min(1. / window)
    second = F.avg_pool1d(series.square(), window, stride=1, padding=pad) / count.clamp_min(1. / window)
    variance = (second - mean.square()).clamp_min(0.)
    # 同一固定地板只防止sqrt在零处出现无穷导数，不把它当作声学噪声底。
    return (variance + 1e-6).sqrt().transpose(1, 2), (count.squeeze(1) * window >= 2. - 1e-5)


def singing_texture_loss(predicted, natural_logmel, acoustic_mask, voiced, *,
                         audio, mel_mean, mel_std, frequency_hz=5000., window_frames=9):
    """输入标准化预测和原自然对数GT；唯一带梯度量为loss。

    不执行神经网络、不调用声码器/FFT、不使用随机数。可以用于普通Mel
    头，也可用于已经计算好的一次Flow起点预测；调用方明确控制梯度边界。
    """
    if (predicted.ndim != 3 or predicted.shape != natural_logmel.shape or min(predicted.shape) < 1
            or acoustic_mask.shape != predicted.shape[:2] or voiced.shape != acoustic_mask.shape
            or acoustic_mask.dtype != torch.bool or voiced.dtype != torch.bool):
        raise ValueError('高频目标要求同形[B,T,Mel]和同帧布尔监督/清浊掩码')
    if (not predicted.is_floating_point() or not natural_logmel.is_floating_point()
            or any(x.device != predicted.device for x in (natural_logmel, acoustic_mask, voiced))):
        raise ValueError('高频预测/参考必须是同设备浮点张量')
    if (type(window_frames) is not int or window_frames < 3 or window_frames % 2 != 1):
        raise ValueError('纹理统计窗必须为至少3帧的奇数')
    for name, value in (('mel_mean', mel_mean), ('mel_std', mel_std), ('frequency_hz', frequency_hz)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(name + '必须为有限实数')
    if mel_std <= 0. or not 0. <= frequency_hz < audio['fmax']:
        raise ValueError('Mel标准差必须为正，高频下界必须小于真实通带上界')
    if predicted.shape[-1] != audio['num_mels']:
        raise ValueError('Mel维度必须与原音频契约一致')
    band = _band_cpu(audio['num_mels'], audio['fmin'], audio['fmax'], frequency_hz).to(predicted.device)
    denominator = band.sum()
    with torch.no_grad():
        valid = acoustic_mask.detach() & torch.isfinite(natural_logmel).all(-1)
        target = torch.where(valid.unsqueeze(-1),
                             (natural_logmel.detach().float() - mel_mean) / mel_std, 0.)
    current = torch.where(valid.unsqueeze(-1), predicted.float(), 0.)
    # 对称真实高频重建：过多和过少都受罚，绝不以全带缩小为目标。
    reconstruction = ((current - target).abs() * band).sum(-1) / denominator
    envelope = _group_mean(reconstruction, valid, voiced)

    def contrast(value):
        mean = (value * band).sum(-1, keepdim=True) / denominator
        return (((value - mean).square() * band).sum(-1) / denominator + 1e-6).sqrt()

    spectral = _group_mean((contrast(current) - contrast(target)).abs(), valid, voiced)
    modulation_parts, supported_parts = [], []
    for group in (valid & voiced, valid & ~voiced):
        current_std, supported = _local_std(current, group, window_frames)
        with torch.no_grad():
            target_std, _ = _local_std(target, group, window_frames)
        selected = group & supported
        value = ((current_std - target_std).abs() * band).sum(-1) / denominator
        count = selected.sum()
        modulation_parts.append(torch.where(selected, value, 0.).sum() / count.clamp_min(1))
        supported_parts.append((count > 0).float())
    modulation = sum(modulation_parts) / sum(supported_parts).clamp_min(1.)
    # 频谱重建为主，纹理为辅；量纲都统一为原模型标准化log-Mel幅度。
    total = envelope + .25 * spectral + .25 * modulation
    return {'loss': total, 'envelope': envelope.detach(), 'contrast': spectral.detach(),
            'modulation': modulation.detach(), 'frames': valid.sum().detach(),
            'voiced_frames': (valid & voiced).sum().detach(),
            'unvoiced_frames': (valid & ~voiced).sum().detach(),
            'frequency_bins': band.sum().detach()}
