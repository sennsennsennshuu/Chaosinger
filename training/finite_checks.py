"""CUDA 多张量有限性检查；保留逐项错误标志，避免每个参数启动完整临时掩码。"""
from __future__ import annotations

import torch


def finite_tensor_flags(values):
    """返回与输入顺序相同的零维 bool 张量列表，不进行主机同步。

    CUDA 实数稠密浮点张量用无穷范数判定：max(abs(x)) 有限当且仅当
    全部元素有限，不引入求和溢出。CPU、复数和特殊布局沿用原isfinite/all；
    空张量按原all语义为true。按设备和dtype分组仍保留每一项的错误位置。
    """
    values = tuple(values)
    flags = [None] * len(values)
    groups = {}
    for index, value in enumerate(values):
        if (value.device.type == 'cuda' and value.is_floating_point()
                and not value.is_complex() and value.layout == torch.strided
                and value.numel() > 0):
            group = groups.setdefault((value.device, value.dtype), [])
            group.append((index, value.detach()))
        else:
            flags[index] = torch.isfinite(value.detach()).all()
    for entries in groups.values():
        norms = torch._foreach_norm([value for _, value in entries], float('inf'))
        # 先stack再isfinite，避免为每个标量分别启动检查kernel。
        checks = torch.isfinite(torch.stack(norms)).unbind()
        for (index, _), check in zip(entries, checks, strict=True):
            flags[index] = check
    return flags
