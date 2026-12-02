"""按真实 Mel 目标选择低能帧，提供默认关闭的声学重建补充项。"""
from __future__ import annotations

import torch


def low_energy_mel_loss(
    normalized_mel: torch.Tensor,
    natural_logmel: torch.Tensor,
    acoustic_mask: torch.Tensor,
    *,
    mel_mean: float,
    mel_std: float,
    logmel_threshold: float = -8.,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回低能组内的对称 L1 和入选帧数；输入频谱形状为 [批次, 帧, Mel]。

    选择条件为有效 GT 的 natural logMel 在 Mel 维的均值不高于阈值。
    这是 Mel 表示层的能量筛选，不是波形 dBFS，也不代表气声或静音标签。
    预测值、voiced、F0 和休止标签均不参与选择，预测无法通过改变自身
    能量逃避监督；原声学有效掩码之外的帧也不会被补充项重新引入。

    重建与原 Mel 项使用相同的归一化空间，但分母只统计入选帧的全部
    Mel 单元，避免这部分误差被大量普通帧稀释。每个频带仍追随真实目标，
    高估与低估受到相同惩罚；不使用零频谱、单边压低或频率截断目标。
    """
    if natural_logmel.ndim != 3 or normalized_mel.shape != natural_logmel.shape:
        raise ValueError('预测与 GT Mel 必须具有相同的 [批次, 帧, Mel] 形状')
    if acoustic_mask.shape != natural_logmel.shape[:-1]:
        raise ValueError('声学有效掩码必须具有与 Mel 对应的 [批次, 帧] 形状')

    # GT、分组和计数均显式断开梯度。阈值只作用于未标准化的自然对数
    # Mel；不能误用 normalized_mel 的均值，否则 mel_mean/std 会改变分组。
    # 非有限 GT 不构成有效参考，整帧排除，避免 -inf 被误判为可信低能帧。
    with torch.no_grad():
        reference = natural_logmel.detach().float()
        selected = (acoustic_mask.detach().bool()
                    & torch.isfinite(reference).all(dim=-1)
                    & (reference.mean(dim=-1) <= logmel_threshold))
        frame_count = selected.sum()
        selected_bins = selected.unsqueeze(-1)
        target = torch.where(selected_bins, (reference - mel_mean) / mel_std, 0.)

    # 先屏蔽非入选单元，再作差，防止 padding 中的 NaN/Inf 经乘零污染损失。
    # 即使没有低能帧，where 仍连接预测计算图，sum / clamp_min 返回可反传零；
    # 无需 .item()/any() 的主机判断，也不创建与模型断开的常量零。
    prediction = torch.where(selected_bins, normalized_mel.float(), 0.)
    error = (prediction - target).abs()
    denominator = (frame_count.to(error.dtype) * natural_logmel.shape[-1]).clamp_min(1.)
    return error.sum() / denominator, frame_count
