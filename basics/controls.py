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
REGISTRATION_STRENGTHS = 'registration_strengths'
# 基础特征只包含录音/乐谱/有效性，不包含声区状态标签。该指纹独立于模型
# 操作合同冻结，复用原音频不意味着接受旧simplex条件缓存或旧checkpoint。
AUDIO_FEATURE_REGISTRY_HASH = 'a22c4c60508cd7bdfa22a66df0e31b55e5c9500bfd1d023d263cb154a54b647f'


def registration_control(revision: int = 2) -> dict[str, Any]:
    """新正式产品只发布独立声区revision2；2.3.5由归档源码独立维护。"""
    if type(revision) is not int or revision != 2:
        raise ValueError('新正式程序只支持独立声区revision2；旧声库请使用2.3.5独立产品')
    names = CATEGORIES['registration']
    return {'version': 'chaosinger.v2.registration.v2', 'encoding': 'independent_strengths_v1',
            'order': list(names), 'state_indices': [12, 13, 14, 15],
            'score_field': REGISTRATION_STRENGTHS, 'intermediate_values_allowed': True}


def registry(revision: int = 2) -> dict[str, Any]:
    """声区是四条独立操作轴；只有起音属于互斥类别，不宣称生理真值。"""
    return {'version': 4, 'continuous': [asdict(s) for s in CONTINUOUS],
            'categorical': {'onset': CATEGORIES['onset']},
            'registration_control': registration_control(revision), 'semantics': CONTROL_SEMANTICS}


def registry_hash(revision: int = 2) -> str:
    payload = json.dumps(registry(revision), sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def feature_registry_hash() -> str:
    """基础录音/谱面容器身份，不能用于模型、教师或具名状态的能力声明。"""
    return AUDIO_FEATURE_REGISTRY_HASH


def registration_revision(contract: Any) -> int:
    """缺失、旧版或残缺声明一律拒绝；不再自动推断旧兼容能力。"""
    if (not isinstance(contract, dict)
            or json.dumps(contract, sort_keys=True, ensure_ascii=False, allow_nan=False)
                != json.dumps(registration_control(), sort_keys=True, ensure_ascii=False, allow_nan=False)):
        raise ValueError('声区合同不兼容或缺失：新正式程序仅接受revision2，旧声库必须使用2.3.5；禁止改标签迁移')
    return 2


def require_registration_compatible(contract: Any, revision: int = 2) -> None:
    """所有模型/条件缓存/教师/状态锚都必须显式声明同一个新合同。"""
    registration_control(revision)
    registration_revision(contract)


def neutral_state_values(revision: int = 2) -> list[float]:
    """无观测的网络初态：四个独立Bernoulli各0.5，不表示生理真值。"""
    registration_control(revision)
    continuous = [2. * (s.neutral - s.lower) / (s.upper - s.lower) - 1. for s in CONTINUOUS]
    return continuous + [.5] * 4 + [1. / 3.] * 3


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


def _registration_strength_curve(value: Any, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逐轴插值；NaN只存在于谱面，跨自动区间不补值、不占用其他轴配额。

    接受轴名到标量/曲线的字典、四项向量，或与旧谱面同形的时间/字典节点。
    缺少的轴等同NaN。含NaN的一段保持自动，有限节点本身仍保留显式值。
    """
    names = CATEGORIES['registration']
    if isinstance(value, (list, tuple)) and len(value) == 4 and all(type(x) in (int, float) for x in value):
        value = dict(zip(names, value, strict=True))
    if not isinstance(value, dict):
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError('registration_strengths必须为轴字典、四项向量或时间/字典节点')
        axes = {name: [] for name in names}
        for node in value:
            if (not isinstance(node, (list, tuple)) or len(node) != 2
                    or not isinstance(node[1], dict) or set(node[1]) - set(names)):
                raise ValueError('registration_strengths曲线节点必须为[秒,轴字典]')
            for name in names:
                axes[name].append([node[0], node[1].get(name, float('nan'))])
        value = axes
    if set(value) - set(names):
        raise ValueError(f'registration_strengths仅支持{names}')
    target = np.zeros((len(times), 4), np.float32)
    mask = np.zeros_like(target)
    for axis, name in enumerate(names):
        raw = value.get(name, float('nan'))
        if type(raw) in (int, float):
            points = [[0., raw]]
        else:
            points = raw
        if not isinstance(points, (list, tuple)) or not points:
            raise ValueError(f'{name}必须为[0,1]/NaN或[[秒,强度],...]')
        seconds, strengths = [], []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(f'{name}曲线节点无效')
            second, strength = point
            if (type(second) not in (int, float) or not math.isfinite(second) or second < 0.
                    or (seconds and second <= seconds[-1])):
                raise ValueError('声区时间必须有限、非负、严格递增')
            if (type(strength) not in (int, float)
                    or (not math.isnan(strength) and (not math.isfinite(strength) or not 0. <= strength <= 1.))):
                raise ValueError('独立声区强度必须为[0,1]内有限数值或NaN自动值')
            seconds.append(second)
            strengths.append(strength)
        seconds, strengths = np.asarray(seconds), np.asarray(strengths)
        right = np.searchsorted(seconds, times, side='right').clip(1, len(seconds)) - 1
        following = (right + 1).clip(0, len(seconds) - 1)
        exact = (times <= seconds[0]) | (times >= seconds[-1]) | (times == seconds[right])
        following = np.where(exact, right, following)
        known = np.isfinite(strengths[right]) & np.isfinite(strengths[following])
        interpolated = np.interp(times, seconds, np.nan_to_num(strengths, nan=0.))
        target[:, axis] = np.where(known, interpolated, 0.).astype(np.float32)
        mask[:, axis] = known.astype(np.float32)
    return target, mask


def encode_overrides(values: dict[str, Any] | None, frames: int, frame_seconds: float, *,
                     registration_control_revision: int = 2) -> dict[str, np.ndarray]:
    """只编码明确给出的轴。NaN变为0+mask0，显式0保留mask1。"""
    registration_control(registration_control_revision)
    if type(frames) is not int or frames <= 0 or not math.isfinite(frame_seconds) or frame_seconds <= 0:
        raise ValueError('控制曲线需要正帧数和正有限帧时长')
    values = {} if values is None else values
    if not isinstance(values, dict):
        raise ValueError('controls必须是具名控制字典')
    if 'registration' in values or 'registration_weights' in values:
        raise ValueError('新正式程序不接受旧声区类别/凸权重，只允许registration_strengths')
    unknown = set(values) - set(CONTROL_NAMES) - {'onset', REGISTRATION_STRENGTHS}
    if unknown:
        raise ValueError(f'不支持的原生参数：{sorted(unknown)}；用inspect-controls查询允许项')
    times = np.arange(frames, dtype=np.float64) * frame_seconds
    result = {'controls': np.zeros((frames, CONTROL_DIM), np.float32),
              'control_mask': np.zeros((frames, CONTROL_DIM), np.float32)}
    for i, name in enumerate(CONTROL_NAMES):
        if name in values:
            result['controls'][:, i] = _curve(values[name], times, name)
            result['control_mask'][:, i] = 1
    target, axis_mask = _registration_strength_curve(values.get(REGISTRATION_STRENGTHS, {}), times)
    result[REGISTRATION_STRENGTHS], result['registration_mask'] = target, axis_mask
    onset = np.full(frames, -1, np.int64)
    if 'onset' in values:
        if values['onset'] not in CATEGORIES['onset']:
            raise ValueError(f"onset必须为{CATEGORIES['onset']}")
        onset[:] = CATEGORIES['onset'].index(values['onset'])
    result['onset'], result['onset_mask'] = onset, (onset >= 0).astype(np.float32)
    return result
