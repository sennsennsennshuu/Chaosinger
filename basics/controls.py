"""v3 可编辑物理量注册表；只允许 Spec 有监督的物理项。

曲线只描述用户明确给出的编辑，未编辑轴通过独立 mask 保持模型原值。
原始分析器的 controls/onset 空头不属于此注册表，不能从这里填造监督。
"""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any

import numpy as np

from basics.contract import (CONTRACT_REVISION, DYNAMICS_NAMES, HF_APERIODIC_NAMES,
    HF_HARMONIC_NAMES, ONSET_NAMES, ORAL_NAMES, STATE_DIM, STATE_FIELDS, STATE_INDEX,
    STATE_NAMES, STATE_SLICES, StateField, contract, contract_hash, neutral_state_values)

ControlSpec = StateField
CATEGORIES = {'onset': ONSET_NAMES}
# F0/清浊走显式声学输入；颤音音分由速率、幅度和音符相位生成，不能
# 作为独立曲线再次覆盖。它仍是完整监督状态的一部分，未删除物理输出。
_DERIVED_OR_CATEGORICAL = {'f0', 'voiced', 'vibrato_cents',
                           'onset_balanced', 'onset_breathy', 'onset_glottal'}
CONTINUOUS = tuple(field for field in STATE_FIELDS if field.name not in _DERIVED_OR_CATEGORICAL)
CONTROL_NAMES = tuple(field.name for field in CONTINUOUS)
CONTROL_DIM = len(CONTINUOUS)
CONTROL_SEMANTICS = 'supervised_physical_states_v3_quality_validity_gated'
_BY_NAME = {field.name: field for field in STATE_FIELDS}


def registry(revision: int = CONTRACT_REVISION) -> dict:
    if type(revision) is not int or revision != CONTRACT_REVISION:
        raise ValueError('v3 注册表只支持 revision=3')
    return {**contract(), 'continuous': [asdict(field) for field in CONTINUOUS],
            'categorical': CATEGORIES, 'semantics': CONTROL_SEMANTICS}


def registry_hash(revision: int = CONTRACT_REVISION) -> str:
    registry(revision)
    return contract_hash()


def feature_registry_hash() -> str:
    """v3 扩展特征独立身份，不能据此复用旧状态缓存。"""
    return contract_hash()


def normalize(name: str, value: float) -> float:
    field = _BY_NAME[name]
    value = float(value)
    if not math.isfinite(value) or not field.lower <= value <= field.upper:
        raise ValueError(f'{name}必须为[{field.lower},{field.upper}]内的有限物理量')
    return 2. * (value - field.lower) / (field.upper - field.lower) - 1.


def denormalize_array(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.shape[-1] != CONTROL_DIM:
        raise ValueError(f'连续控制需要{CONTROL_DIM}维，旧控制缓存不允许混载')
    lower = np.array([field.lower for field in CONTINUOUS], np.float32)
    scale = np.array([field.upper - field.lower for field in CONTINUOUS], np.float32)
    return (values + 1.) * .5 * scale + lower


def _curve(value: Any, times: np.ndarray, name: str) -> np.ndarray:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return np.full(len(times), normalize(name, value), dtype=np.float32)
    points = np.asarray(value, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
            or not np.isfinite(points).all() or (points[:, 0] < 0).any()
            or (np.diff(points[:, 0]) <= 0).any()):
        raise ValueError(f'{name}应为有限标量或时间非负且严格递增的[[秒,值],...]')
    return np.interp(times, points[:, 0], [normalize(name, point) for point in points[:, 1]]).astype(np.float32)


def encode_overrides(values: dict | None, frames: int, frame_seconds: float) -> dict[str, np.ndarray]:
    """产出同状态宽度的覆盖值与逐轴掩码；未指定项为零+mask0。"""
    if (type(frames) is not int or frames <= 0 or not math.isfinite(frame_seconds)
            or frame_seconds <= 0):
        raise ValueError('编辑曲线需要正帧数和正有限帧时长')
    values = {} if values is None else values
    if not isinstance(values, dict) or set(values) - set(CONTROL_NAMES) - {'onset'}:
        raise ValueError('只接受v3具名物理量及onset，不接受旧控制或声区字段')
    target = np.zeros((frames, STATE_DIM), dtype=np.float32)
    mask = np.zeros_like(target)
    times = np.arange(frames, dtype=np.float64) * frame_seconds
    for name, value in values.items():
        if name == 'onset':
            if value not in ONSET_NAMES:
                raise ValueError(f'onset必须为{ONSET_NAMES}')
            for choice in ONSET_NAMES:
                index = STATE_INDEX['onset_' + choice]
                target[:, index] = normalize('onset_' + choice, float(choice == value))
                mask[:, index] = 1.
        else:
            index = STATE_INDEX[name]
            target[:, index] = _curve(value, times, name)
            mask[:, index] = 1.
    return {'state': target, 'state_mask': mask}
