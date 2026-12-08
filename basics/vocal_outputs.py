"""v3 VAR公开物理输出；状态顺序、单位与ONNX接口共用唯一契约。"""
from __future__ import annotations

import numpy as np
from basics.contract import (CONTRACT_REVISION, ONNX_INTERFACE, STATE_DIM,
    STATE_FIELDS, STATE_NAMES, contract)

VOCAL_PARAMETER_NAMES = STATE_NAMES
VARIANCE_CORE_OUTPUTS = ('durations', 'condition_state', 'base_cents',
                         'transition_cents', 'vibrato_cents', 'f0', 'voiced')
VARIANCE_OUTPUT_NAMES = tuple(dict.fromkeys(VARIANCE_CORE_OUTPUTS + STATE_NAMES))
VARIANCE_INTERFACE = ONNX_INTERFACE


def vocal_output_contract(revision: int = CONTRACT_REVISION) -> dict:
    if type(revision) is not int or revision != CONTRACT_REVISION:
        raise ValueError('v3物理输出不支持旧revision')
    return {**contract(), 'source': 'condition_state', 'shape': 'float32_B_T',
            'parameters': {field.name: {'state_index': index, 'unit': field.unit,
                'lower': field.lower, 'upper': field.upper,
                'encoding': 'decoded_linear_physical_v3'}
                for index, field in enumerate(STATE_FIELDS)}}


def decode_named_vocal_state(state, frame_mask) -> dict:
    """NumPy离线解码同一32维状态；旧缓存必须在进入解码前显式拒绝。"""
    state, mask = np.asarray(state), np.asarray(frame_mask)
    if (not np.issubdtype(state.dtype, np.floating) or state.ndim != 3
            or state.shape[-1] != STATE_DIM or mask.shape != state.shape[:2]
            or mask.dtype != np.bool_ or not np.isfinite(state).all()
            or (np.abs(state) > 1.00001).any()):
        raise ValueError('具名物理解码需要有限[B,T,32]和bool[B,T]，不接受旧19维')
    return {field.name: ((state[..., index] + np.float32(1.))
             * np.float32(.5 * (field.upper - field.lower)) + np.float32(field.lower)) * mask
            for index, field in enumerate(STATE_FIELDS)}
