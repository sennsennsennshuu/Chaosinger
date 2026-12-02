"""训练、试听与 ONNX 共用的 PC-NSF 主波形和声门辅助接线。"""
from __future__ import annotations

import math

import torch


def render_acoustic_waveform(vocoder, source_filter, parameters, mel, f0, voiced, mask,
                            *noise, supplement=True):
    """按明确版本渲染，避免新旧检查点的波形语义被静默替换。

    revision 0/1 保留历史的输出端相加。revision 2 只对主声码器激励做
    有界补充：共享实际内部相位、source_conv 和所有后续卷积，不再独立
    生成一条输出波形与完整 PC-NSF 声音叠加。关闭补充直接走原路径。
    """
    if not supplement:
        return vocoder(mel, f0, *noise)
    if source_filter.revision != 2:
        source = source_filter(parameters, f0, voiced, mask)
        return (vocoder(mel, f0, *noise) + source).clamp(-1., 1.)
    generator = vocoder.generator
    if not generator.mini_nsf:
        raise ValueError('声门 revision 2 仅支持已验证的 PC-NSF mini_nsf 激励接口')
    # 相位只积分一次。沿用预训练声码器的实际源采样率、采样起点和数值精度。
    phase = generator.source_phase(f0)
    carrier = torch.sin(2. * math.pi * phase).to(f0.dtype)
    residual = source_filter.render_residual(parameters, f0, voiced, mask, phase,
        source_hop=generator.upp, source_sample_rate=generator.source_sr)
    source = carrier + residual[:, None, :].to(carrier.dtype)
    return vocoder.forward_with_source(mel, f0, source, *noise)
