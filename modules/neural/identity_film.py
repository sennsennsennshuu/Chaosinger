"""v3逐层歌手身份FiLM；使用同一完整歌手表，不另建漂移的身份来源。"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from modules.neural.blocks import apply_mask


def create_identity_modulations(width, layers):
    """在当前设备上下文构造，兼容meta计数；每层增量严格零初始化。"""
    if type(width) is not int or width <= 0 or type(layers) is not int or layers <= 0:
        raise ValueError('身份FiLM宽度和层数必须为正整数')
    result = nn.ModuleList(nn.Linear(width, 2 * width, bias=False) for _ in range(layers))
    for projection in result:
        nn.init.zeros_(projection.weight)
    return result


def identity_phonator(stack, x, mask, state, identity, modulations):
    """每层norm_out后重新注入同一句歌手向量；完整物理状态仍传给每一层。"""
    if len(modulations) != len(stack.layers):
        raise ValueError('身份FiLM必须与真实发声器逐层对应')
    if identity.ndim == 2:
        identity = identity.unsqueeze(1)
    if (identity.ndim != 3 or identity.shape[0] != x.shape[0]
            or identity.shape[1] not in (1, x.shape[1]) or identity.shape[-1] != x.shape[-1]):
        raise ValueError('身份必须为同batch、同宽度的[B,D]/[B,1,D]/[B,T,D]')
    for layer, projection in zip(stack.layers, modulations, strict=True):
        if stack.training and stack.use_checkpoint and torch.is_grad_enabled():
            x = checkpoint(layer, x, mask, state, use_reentrant=False)
        else:
            x = layer(x, mask, state)
        scale, shift = projection(identity.to(x.dtype)).chunk(2, -1)
        x = apply_mask(x * (1. + .25 * scale.tanh()) + .25 * shift.tanh(), mask)
    return x
