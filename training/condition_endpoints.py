"""实验性整句教师端点选择；局部CPU随机流不改变主训练随机状态。"""
from __future__ import annotations

import math
import torch


def sentence_endpoint_mask(batch_size, observed, *, seed, step, rank_salt=0):
    """返回CPU bool[B,1]：True选择记录端点，整句共用同一选择。

    每次使用显式种子重建局部Generator，恢复同一步时可精确重放。rank_salt
    只允许调用方传入固定整数，不探测分布式状态，也不消耗主CPU/CUDA随机流。
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('整句选择需要非空整数批量')
    if isinstance(observed, bool) or not isinstance(observed, (int, float)) or not math.isfinite(observed) or not 0. <= observed <= 1.:
        raise ValueError('记录比例必须是[0,1]内的有限数值')
    if any(type(value) is not int for value in (seed, step, rank_salt)) or step < 0:
        raise ValueError('seed、step和固定rank盐必须为整数，step不能为负')
    local_seed = seed + 104729 * step + rank_salt
    if not 0 <= local_seed < 2 ** 64:
        raise ValueError('局部随机种子超出torch.Generator支持范围')
    # 两个端点无需抽样；CPU设备和dtype都显式指定，不受默认设备/精度影响。
    if observed == 0. or observed == 1.:
        return torch.full((batch_size, 1), observed == 1., dtype=torch.bool, device='cpu')
    generator = torch.Generator(device='cpu')
    generator.manual_seed(local_seed)
    return torch.rand((batch_size, 1), generator=generator, device='cpu', dtype=torch.float32) < observed


def select_condition_endpoints(recorded_f0, recorded_voice, teacher_f0, teacher_voice, *,
                               observed, seed, step, rank_salt=0):
    """从合法物理端点逐句选择F0和布尔UV，并返回可供外层汇总的选择掩码。

    不重算、插值、平滑或截断F0。原端点清音/补齐帧的零值自然保留；
    torch.where保留被选端点的梯度，选择掩码本身不带梯度。
    """
    if (not all(isinstance(x, torch.Tensor) for x in (recorded_f0, recorded_voice, teacher_f0, teacher_voice))
            or recorded_f0.ndim != 2 or any(x.shape != recorded_f0.shape for x in (recorded_voice, teacher_f0, teacher_voice))
            or not recorded_f0.is_floating_point() or teacher_f0.dtype != recorded_f0.dtype
            or recorded_voice.dtype != torch.bool or teacher_voice.dtype != torch.bool
            or any(x.device != recorded_f0.device for x in (recorded_voice, teacher_f0, teacher_voice))):
        raise ValueError('端点必须是同形状/设备的浮点F0[B,T]和bool清浊[B,T]')
    selected = sentence_endpoint_mask(recorded_f0.shape[0], observed, seed=seed, step=step,
                                      rank_salt=rank_salt).to(device=recorded_f0.device)
    return (torch.where(selected, recorded_f0, teacher_f0),
            torch.where(selected, recorded_voice, teacher_voice), selected)


def summarize_endpoint_selection(recording_mask):
    """按需汇总真实抽样计数；调用方主动使用，teacher_conditions不隐式同步设备。"""
    if (not isinstance(recording_mask, torch.Tensor) or recording_mask.dtype != torch.bool
            or recording_mask.ndim != 2 or recording_mask.shape[1] != 1 or recording_mask.shape[0] < 1):
        raise ValueError('选择摘要需要非空bool[B,1]掩码')
    recorded = int(recording_mask.detach().to(device='cpu').sum().item())
    total = recording_mask.shape[0]
    return {'sentences': total, 'recording_selected': recorded, 'teacher_selected': total - recorded,
            'realized_recording_ratio': recorded / total}
