"""Acoustic revision=2 的逐层身份调制；复用真实发声器及原状态控制路径。"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from modules.neural.blocks import SequenceStack, apply_mask


def create_identity_modulations(width: int, layers: int) -> nn.ModuleList:
    """每层独立零投影，共享调用方提供的歌手向量，不创建第二份身份表。

    在 CPU 构造后由父模型统一迁移设备；fork_rng 保证新增 Linear 的默认随机
    初始化不推进原模型的主随机流，且不初始化或访问任何 CUDA 设备。
    """
    if type(width) is not int or width <= 0 or type(layers) is not int or layers <= 0:
        raise ValueError('身份FiLM的宽度和层数必须为正整数')
    with torch.random.fork_rng(devices=[]):
        result = nn.ModuleList(nn.Linear(width, 2 * width, bias=False, device='cpu')
                               for _ in range(layers))
        for projection in result:
            nn.init.zeros_(projection.weight)
    return result


def identity_phonator(stack: SequenceStack, x: torch.Tensor, mask: torch.Tensor,
                      state: torch.Tensor | None, identity: torch.Tensor,
                      modulations: nn.ModuleList) -> torch.Tensor:
    """在每个真实 block 的 norm_out 后注入有界身份 FiLM。

    原 block 始终收到原 state；不编辑、替换或重新编码 state19/F0/UV。
    identity 支持 [B,D]、[B,1,D] 以及同帧轴的 [B,T,D]，不跨句广播。
    checkpoint 的三个触发条件及 use_reentrant=False 与 SequenceStack 一致。
    投影放在 checkpoint 外，冻结旧 block 时仍能学习新投影。
    """
    if len(modulations) != len(stack.layers):
        raise ValueError('身份FiLM投影必须与真实发声器层数逐层对应')
    if x.ndim != 3 or mask.dtype != torch.bool or mask.shape != x.shape[:2]:
        raise ValueError('身份FiLM需要[B,T,D]内容与bool[B,T]掩码')
    if identity.ndim == 2:
        identity = identity.unsqueeze(1)
    if (identity.ndim != 3 or identity.shape[0] != x.shape[0]
            or identity.shape[1] not in (1, x.shape[1]) or identity.shape[2] != x.shape[2]):
        raise ValueError('歌手向量必须与内容的batch、宽度及单帧/整句帧轴对应')
    for layer, projection in zip(stack.layers, modulations):
        if stack.training and stack.use_checkpoint and torch.is_grad_enabled():
            x = checkpoint(layer, x, mask, state, use_reentrant=False)
        else:
            x = layer(x, mask, state)
        scale, shift = projection(identity).to(x.dtype).chunk(2, dim=-1)
        modified = apply_mask(x * (1 + .25 * torch.tanh(scale)) + .25 * torch.tanh(shift), mask)
        # 原 block 已屏蔽 padding；保留其有符号零，使零初始化连 padding 位型也一致。
        x = torch.where(mask.unsqueeze(-1), modified, x)
    return x
