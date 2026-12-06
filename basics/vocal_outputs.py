"""VAR 的具名声乐输出契约；原八组输出与实际生成状态保持同源。"""
from __future__ import annotations

from basics.controls import CATEGORIES, CONTINUOUS, CONTROL_DIM, CONTROL_SEMANTICS


VARIANCE_CORE_OUTPUTS = ('durations', 'f0', 'voiced', 'condition_state', 'base_cents',
                         'transition_cents', 'vibrato_cents', 'periodicity_proxy')
VOCAL_PARAMETER_NAMES = (tuple(spec.name for spec in CONTINUOUS)
    + tuple('registration_' + name for name in CATEGORIES['registration'])
    + tuple('onset_' + name for name in CATEGORIES['onset']))
VARIANCE_OUTPUT_NAMES = VARIANCE_CORE_OUTPUTS + VOCAL_PARAMETER_NAMES
VARIANCE_INTERFACE = 'chaosinger.v2.onnx.variance.v4'


def vocal_output_contract(revision: int = 2) -> dict:
    """返回发布白名单：操作轴不冒充已测量的生理参数或校准后概率。"""
    from basics.controls import registration_control
    registration_control(revision)
    parameters = {}
    for index, spec in enumerate(CONTINUOUS):
        parameters[spec.name] = {'state_index': index, 'title': spec.title,
            'unit': spec.unit, 'lower': spec.lower, 'upper': spec.upper,
            'encoding': 'denormalized_continuous_state', 'definition': spec.definition,
            'evidence_required': spec.evidence_required}
    index = CONTROL_DIM
    for group, choices in CATEGORIES.items():
        for name in choices:
            parameters[group + '_' + name] = {'state_index': index, 'unit': 'weight',
                'lower': 0., 'upper': 1., 'encoding': 'state_weight',
                'definition': '模型参与生成的连续权重；不代表人体比例或已校准类别概率。'}
            index += 1
    for name in CATEGORIES['registration']:
        parameters['registration_' + name].update(unit='relative', encoding='independent_strengths_v1',
            definition='逐轴独立的模型操作强度，不归一化、不代表生理比例或已校准概率。')
    return {'version': f'chaosinger.v2.vocal_outputs.v{revision}',
        'source': 'condition_state', 'shape': 'float32_B_T', 'padding_value': 0.,
        'parameters': parameters, 'semantics': CONTROL_SEMANTICS}


def decode_named_vocal_state(state, frame_mask) -> dict:
    """为旧版状态消费者提供同一公开单位的 NumPy 解码；不用于替代图内输出。

    新图直接给出这些字段。此函数只用于读取旧接口／比较历史参考，输入必须
    保留完整的 19 维实际生成状态及帧掩码，不得把别的代理硬赋成具名参数。
    """
    import numpy as np
    state = np.asarray(state)
    mask = np.asarray(frame_mask)
    if state.ndim != 3 or state.shape[-1] != len(VOCAL_PARAMETER_NAMES) or mask.shape != state.shape[:2]:
        raise ValueError('具名声乐解码需要 B×T×19 状态和 B×T 帧掩码')
    result = {}
    for index, spec in enumerate(CONTINUOUS):
        result[spec.name] = ((state[..., index] + np.float32(1.))
            * np.float32(.5 * (spec.upper - spec.lower)) + np.float32(spec.lower)) * mask
    for index, name in enumerate(VOCAL_PARAMETER_NAMES[CONTROL_DIM:], start=CONTROL_DIM):
        result[name] = state[..., index].copy()
    return result
