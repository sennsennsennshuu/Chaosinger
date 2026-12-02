"""双精度谐波恒等式执行候选：少量原三角函数与平衡复乘，不改变谐波集合。

原16个谐波逐点计算cos(nθ)/sin(nθ)。由e^(i(a+b))=e^ia e^ib可用
四轮平衡复乘生成同一16阶基底；仍用原float64相位/角度，不降精度或改时钟。
候选仅由显式scope选择，必须通过真实波形/VJP门槛后才能正式启用。
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from types import MethodType

import torch


def harmonic_basis_recurrence(phase, f0_shape, source_hop, harmonics):
    """返回与原广播一致的[B,T,16,source_hop]双精度cos/sin基底。"""
    if phase.dtype!=torch.float64 or harmonics.numel()!=16:
        raise ValueError('谐波恒等式候选仅接受原float64相位及16阶基底')
    angle=(2.*math.pi)*phase.reshape(*f0_shape,source_hop)[:,:,None,:]
    cosine,sine=angle.cos(),angle.sin()
    for _ in range(4):
        last_c,last_s=cosine[:,:,-1:,:],sine[:,:,-1:,:]
        next_c=cosine*last_c-sine*last_s
        next_s=sine*last_c+cosine*last_s
        cosine=torch.cat((cosine,next_c),dim=2)
        sine=torch.cat((sine,next_s),dim=2)
    return cosine,sine


@contextmanager
def harmonic_recurrence_execution(source_filter):
    """临时替换基底计算，原系数、限带、幅度预算、插值及VJP全部复用。"""
    if '_harmonic_basis' in source_filter.__dict__:
        raise ValueError('谐波候选不能覆盖已有实例方法或嵌套')

    def basis(current,phase,shape,source_hop,parameters):
        return harmonic_basis_recurrence(phase,shape,source_hop,current.harmonics.to(parameters))

    source_filter._harmonic_basis=MethodType(basis,source_filter)
    try:
        yield
    finally:
        del source_filter._harmonic_basis
