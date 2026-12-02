"""RMVPE 音高解码与时间轴对齐；输出仅为 F0/清浊观察。"""

from __future__ import annotations

from functools import lru_cache
from math import isfinite
from numbers import Integral, Real

import numpy as np
import torch

from .constants import CONST, N_CLASS


def _validate_hidden(hidden, thred):
    """拒绝无效概率，不让缺失观察伪装成有效音高。"""
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[-1] != N_CLASS:
        raise ValueError(f"RMVPE hidden 必须为 [B,T,{N_CLASS}]")
    if hidden.shape[0] == 0 or not hidden.is_floating_point():
        raise ValueError("RMVPE hidden 必须有非空 batch 且为浮点概率")
    if isinstance(thred, bool) or not isinstance(thred, Real) or not isfinite(thred) or not 0 <= thred <= 1:
        raise ValueError("RMVPE 清浊阈值必须位于 [0,1]")
    values = hidden.detach().float()
    if not bool(torch.isfinite(values).all()) or bool(((values < 0) | (values > 1)).any()):
        raise ValueError("RMVPE hidden 包含无效概率")
    return values


def to_local_average_f0(hidden, center=None, thred=0.03):
    """在峰值附近九个音高类别内加权；不把清音插值成有声帧。"""
    hidden = _validate_hidden(hidden, thred)
    if hidden.shape[1] == 0:
        return hidden.new_empty(hidden.shape[:2]).squeeze(0).cpu().numpy()
    indices = torch.arange(N_CLASS, device=hidden.device)[None, None, :]
    cents_table = indices.to(dtype=torch.float32) * 20 + CONST
    if center is None:
        center = hidden.argmax(dim=2, keepdim=True)
    elif center.shape != (*hidden.shape[:2], 1) or center.device != hidden.device:
        raise ValueError("RMVPE 解码中心的形状或设备错误")
    if bool(((center < 0) | (center >= N_CLASS)).any()):
        raise ValueError("RMVPE 解码中心超出类别范围")
    selected = (indices >= (center - 4).clamp_min(0)) & (indices < (center + 5).clamp_max(N_CLASS))
    weights = hidden * selected
    weight_sum = weights.sum(dim=2)
    cents = (weights * cents_table).sum(dim=2) / weight_sum.clamp_min(torch.finfo(torch.float32).tiny)
    voiced = (hidden.max(dim=2).values >= thred) & (weight_sum > 0)
    f0 = torch.where(voiced, 10.0 * torch.pow(2.0, cents / 1200.0), torch.zeros_like(cents))
    return f0.squeeze(0).cpu().numpy().astype(np.float32, copy=False)


@lru_cache(maxsize=1)
def _viterbi_log_transition():
    """只缓存 CPU 数值矩阵；零概率转移保持不可达，不依赖 librosa。"""
    positions = np.arange(N_CLASS)
    transition = np.maximum(30 - np.abs(positions[:, None] - positions[None, :]), 0).astype(np.float64)
    transition /= transition.sum(axis=1, keepdims=True)
    result = np.full_like(transition, -np.inf)
    np.log(transition, out=result, where=transition > 0)
    result.setflags(write=False)
    return result


def to_viterbi_f0(hidden, thred=0.03):
    """保留原接口的可选 HMM 解码；算法未切换成其他音高提取器。"""
    values = _validate_hidden(hidden, thred)
    if values.shape[0] != 1:
        raise ValueError("RMVPE 可选 Viterbi 解码要求 batch=1")
    if values.shape[1] == 0:
        return np.empty(0, dtype=np.float32)
    probabilities = values[0].cpu().numpy().astype(np.float64)
    totals = probabilities.sum(axis=1, keepdims=True)
    probabilities = np.divide(probabilities, totals, out=np.full_like(probabilities, 1.0 / N_CLASS), where=totals > 0)
    emissions = np.log(np.maximum(probabilities, np.finfo(np.float64).tiny))
    transition = _viterbi_log_transition()
    backpointers = np.empty((len(probabilities), N_CLASS), dtype=np.int16)
    scores = emissions[0] - np.log(N_CLASS)
    destinations = np.arange(N_CLASS)
    for frame in range(1, len(probabilities)):
        candidates = scores[:, None] + transition
        parents = candidates.argmax(axis=0)
        backpointers[frame] = parents
        scores = candidates[parents, destinations] + emissions[frame]
    path = np.empty(len(probabilities), dtype=np.int64)
    path[-1] = scores.argmax()
    for frame in range(len(path) - 1, 0, -1):
        path[frame - 1] = backpointers[frame, path[frame]]
    center = torch.from_numpy(path).to(hidden.device)[None, :, None]
    return to_local_average_f0(hidden, center=center, thred=thred)


def align_f0_to_frames(f0, source_step, target_step, n_frames):
    """按真实秒时间戳重采样 F0，清浊取最近观察且只在相邻浊音间线性插值。

    不跨越清音补出连续曲线，不把整个长度按 linspace 拉伸，也不向观察时间轴
    之外无限外推。单帧浊音仍可在其最近邻时间区间保留。
    """
    if isinstance(n_frames, bool) or not isinstance(n_frames, Integral) or n_frames < 0:
        raise ValueError("n_frames 必须为非负整数")
    if any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) or x <= 0 for x in (source_step, target_step)):
        raise ValueError("F0 源和目标帧间隔必须为正有限秒数")
    values = np.asarray(f0, dtype=np.float32)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("F0 观察必须为非负、有限的一维数组")
    if n_frames == 0:
        return np.empty(0, dtype=np.float32)
    if values.size == 0:
        raise ValueError("非空目标帧不能从空 F0 观察生成")
    positions = np.arange(n_frames, dtype=np.float64) * (target_step / source_step)
    nearest = np.floor(positions + 0.5).astype(np.int64)
    valid = (nearest >= 0) & (nearest < len(values))
    nearest = nearest.clip(0, len(values) - 1)
    left = np.floor(positions).astype(np.int64).clip(0, len(values) - 1)
    right = (left + 1).clip(0, len(values) - 1)
    alpha = positions - left
    result = values[nearest].copy()
    both_voiced = (values[left] > 0) & (values[right] > 0) & valid
    result[both_voiced] = (
        values[left[both_voiced]] * (1.0 - alpha[both_voiced])
        + values[right[both_voiced]] * alpha[both_voiced]
    )
    result[~valid] = 0.0
    return np.ascontiguousarray(result, dtype=np.float32)
