"""原生声乐参数契约。名称是操作目标，标注/干预验收才是语义证据。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ControlSpec:
    """归一化边界用于网络编码，不代表可从话筒测得的生理百分比。"""
    name: str
    title: str
    lower: float
    upper: float
    neutral: float
    unit: str
    definition: str
    evidence_required: str


CONTINUOUS = (
    ControlSpec('breath_support', '气息支持协调', 0, 1, .5, 'relative', '歌者对持续气息支持的操作与感知评分；不是肺压或流量。', '同歌者同乐句的指令/评分或成对录音'),
    ControlSpec('vocal_effort', '发声用力感', 0, 1, .5, 'relative', '保持内容条件时主观发声投入程度；不等于录音响度。', '带发声指令的相对等级与听评'),
    ControlSpec('adduction', '声门内收协调', 0, 1, .5, 'relative', '操作性的内收协调轴；不等于闭合商、接触商或肌肉激活。', '指令/专家评分；若有EGG必须另记测量定义'),
    ControlSpec('breathiness', '气声程度', 0, 1, .3, 'relative', '持续发声中气声的感知程度；清辅音不能作为气声标签。', '音素/音高受控的气声标注与盲听'),
    ControlSpec('vocal_weight', '声带厚薄/声重感', 0, 1, .5, 'relative', '现代声乐中的轻重发声操作目标；不是声带质量测量。', '受控发声指令及感知等级'),
    ControlSpec('vowel_openness', '元音开合', 0, 1, .5, 'relative', '保留音素身份条件下的元音开合变化。', '元音受控标注与可懂度验收'),
    ControlSpec('resonance_brightness', '共鸣明暗', 0, 1, .5, 'relative', '受音高/元音条件约束的音色明暗操作目标。', '同条件明暗对比与听评；频带比不是真值'),
    ControlSpec('twang', 'Twang集中感', 0, 1, .3, 'relative', '现代声乐中的集中/穿透感操作轴；不以鼻音替代。', 'Twang指令/专家标注与跨元音听评'),
    ControlSpec('nasality', '鼻化程度', 0, 1, .3, 'relative', '发声鼻化的感知目标；不等于固定频带能量。', '区分鼻辅音与持续鼻化的受控标注'),
    ControlSpec('legato', '连音协调', 0, 1, .7, 'relative', '音符与发音衔接的连续程度；不改写歌词或强制音素时长。', '乐句级连音/断音标注与边界听评'),
    ControlSpec('vibrato_rate_hz', '颤音速率', 0, 12, 5.5, 'Hz', '稳定有声片段中基频周期性调制的每秒周期数。', '排除滑音/转音后对有效持续段测量或标注'),
    ControlSpec('vibrato_extent_cents', '颤音幅度', 0, 200, 25, 'cents', '稳定有声片段中颤音的单边音分幅度，非峰峰值。', '明确稳态窗口、去趋势与测量置信度'),
)
CATEGORIES = {'registration': ('chest', 'head', 'mix', 'falsetto'), 'onset': ('balanced', 'breathy', 'glottal')}
CONTROL_NAMES = tuple(spec.name for spec in CONTINUOUS)
CONTROL_DIM = len(CONTINUOUS)
STATE_DIM = CONTROL_DIM + sum(map(len, CATEGORIES.values()))
_BY_NAME = {spec.name: spec for spec in CONTINUOUS}


CONTROL_SEMANTICS = 'audio_learned_states_require_independent_control_validation'
REGISTRATION_WEIGHTS = 'registration_weights'
REGISTRATION_WEIGHT_TOLERANCE = 1e-6


def registration_control() -> dict[str, Any]:
    """声明公开覆盖接口；模型状态顺序和训练注册表指纹保持不变。"""
    names = CATEGORIES['registration']
    return {'version': 'chaosinger.v2.registration.v1', 'encoding': 'convex_weights_v1',
            'order': list(names), 'state_indices': list(range(CONTROL_DIM, CONTROL_DIM + len(names))),
            'score_field': REGISTRATION_WEIGHTS, 'intermediate_values_allowed': True}


def registry() -> dict[str, Any]:
    """合成接口与模型内部状态共用尺寸和顺序。具名控制的实际效果由独立测量和听评验证。"""
    return {'version': 3, 'continuous': [asdict(s) for s in CONTINUOUS], 'categorical': CATEGORIES,
            'semantics': CONTROL_SEMANTICS}


def registry_hash() -> str:
    payload = json.dumps(registry(), sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def normalize(name: str, value: float) -> float:
    spec = _BY_NAME[name]
    value = float(value)
    if not math.isfinite(value) or not spec.lower <= value <= spec.upper:
        raise ValueError(f'{name} 必须位于 [{spec.lower}, {spec.upper}]，实际为 {value}')
    return 2 * (value - spec.lower) / (spec.upper - spec.lower) - 1


def denormalize_array(values: np.ndarray) -> np.ndarray:
    lower = np.array([s.lower for s in CONTINUOUS], dtype=np.float32)
    scale = np.array([s.upper - s.lower for s in CONTINUOUS], dtype=np.float32)
    return (values + 1) * .5 * scale + lower


def _curve(value: Any, times: np.ndarray, name: str) -> np.ndarray:
    """用户可以给标量或 [[秒,值],...]；连续曲线只在给定结点间线性插值。"""
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        return np.full(len(times), normalize(name, value), dtype=np.float32)
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
        raise ValueError(f'{name} 应为标量或 [[秒,值],...]')
    if not np.isfinite(points).all() or (points[:, 0] < 0).any() or (np.diff(points[:, 0]) <= 0).any():
        raise ValueError(f'{name} 时间结点必须有限、非负且严格递增')
    encoded = [normalize(name, v) for v in points[:, 1]]
    return np.interp(times, points[:, 0], encoded).astype(np.float32)


def _registration_curve(value: Any, times: np.ndarray) -> np.ndarray:
    """各节点分别检查凸权重，再逐列插值；端点权重延伸至乐句两端。"""
    names = CATEGORIES['registration']

    def weights(point):
        if not isinstance(point, dict) or not point or set(point) - set(names):
            raise ValueError(f'{REGISTRATION_WEIGHTS} 的每个节点必须用 {names} 指定权重')
        row = [point.get(name, 0.) for name in names]
        if any(type(weight) not in (int, float) or not 0. <= weight <= 1. for weight in row):
            raise ValueError(f'{REGISTRATION_WEIGHTS} 权重必须是 [0, 1] 内的有限数值')
        if not math.isclose(math.fsum(row), 1., rel_tol=0., abs_tol=REGISTRATION_WEIGHT_TOLERANCE):
            raise ValueError(f'{REGISTRATION_WEIGHTS} 权重之和必须为 1')
        return row

    if isinstance(value, dict):
        return np.broadcast_to(np.asarray(weights(value), dtype=np.float32), (len(times), len(names))).copy()
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f'{REGISTRATION_WEIGHTS} 应为权重字典或 [[秒, 权重字典], ...]')
    seconds, rows = [], []
    max_seconds = float(np.finfo(np.float64).max)
    for point in value:
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            raise ValueError(f'{REGISTRATION_WEIGHTS} 曲线节点必须为 [秒, 权重字典]')
        second, row = point
        if (type(second) not in (int, float) or not 0. <= second <= max_seconds
                or (seconds and second <= seconds[-1])):
            raise ValueError(f'{REGISTRATION_WEIGHTS} 时间节点必须有限、非负且严格递增')
        seconds.append(second)
        rows.append(weights(row))
    return np.column_stack([np.interp(times, seconds, column) for column in zip(*rows, strict=True)]).astype(np.float32)


def encode_overrides(values: dict[str, Any] | None, frames: int, frame_seconds: float, *,
                     continuous_registration: bool = True) -> dict[str, np.ndarray]:
    """只编码用户明确给出的轴；未给出的轴保留模型先验，绝不补成中性控制。"""
    if frames <= 0:
        raise ValueError('控制曲线必须对应至少一帧')
    values = values or {}
    unknown = set(values) - set(CONTROL_NAMES) - set(CATEGORIES) - {REGISTRATION_WEIGHTS}
    if REGISTRATION_WEIGHTS in values and 'registration' in values:
        raise ValueError(f'registration 与 {REGISTRATION_WEIGHTS} 只能指定其中一个')
    if REGISTRATION_WEIGHTS in values and not continuous_registration:
        raise ValueError('此版本的 Variance ONNX 仅支持声区单选。连续声区需要重新导出。')
    if unknown:
        raise ValueError(f'不支持的原生参数：{sorted(unknown)}；用 inspect-controls 查询允许项')
    times = np.arange(frames, dtype=np.float64) * frame_seconds
    result = {'controls': np.zeros((frames, CONTROL_DIM), np.float32),
              'control_mask': np.zeros((frames, CONTROL_DIM), np.float32)}
    for i, name in enumerate(CONTROL_NAMES):
        if name in values:
            result['controls'][:, i] = _curve(values[name], times, name)
            result['control_mask'][:, i] = 1
    for name, choices in CATEGORIES.items():
        ids = np.full(frames, -1, np.int64)
        if name in values:
            if values[name] not in choices:
                raise ValueError(f'{name} 必须为 {choices}')
            ids[:] = choices.index(values[name])
        mask = ids >= 0
        if name == 'registration' and continuous_registration:
            if REGISTRATION_WEIGHTS in values:
                result[REGISTRATION_WEIGHTS] = _registration_curve(values[REGISTRATION_WEIGHTS], times)
                mask[:] = True
            else:
                # 单选就是一个权重端点；零掩码时模型保留其学习到的先验。
                target = np.zeros((frames, len(choices)), np.float32)
                target[mask, ids[mask]] = 1.
                result[REGISTRATION_WEIGHTS] = target
        else:
            result[name] = ids
        result[f'{name}_mask'] = mask.astype(np.float32)
    return result
