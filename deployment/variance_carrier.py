"""VAR载波与旧ACO状态坐标的显式产品契约；不改图输出或模型权重。

新VAR的真实颤音已进入F0。旧ACO训练时两载波轴近似为-1，直接把新速率
送入这些旧坐标会重复改变声学条件。只有发布者明确绑定接收图后才做转换；
旧包缺少声明时逐位保持原路径，未来适应新坐标的ACO也不能误用旧桥。
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np


_KEYS = {'revision', 'mode', 'state_indices', 'reference_state',
         'source_model_sha256', 'target_model_sha256'}
_MODE = 'vibrato_in_f0_neutral_acoustic_carrier_v1'


def validate_carrier_contract(contract, *, source_manifest=None, acoustic_manifest=None):
    """字段白名单、固定两轴及双图SHA绑定；未知键和其它ACO均拒绝。"""
    if contract is None:
        return None
    if (not isinstance(contract, dict) or set(contract) != _KEYS
            or type(contract.get('revision')) is not int or contract['revision'] != 1
            or contract.get('mode') != _MODE
            or type(contract.get('state_indices')) is not list
            or any(type(i) is not int for i in contract['state_indices'])
            or contract['state_indices'] != [10, 11]
            or type(contract.get('reference_state')) is not list
            or any(type(v) is not float for v in contract['reference_state'])
            or contract['reference_state'] != [-1., -1.]):
        raise ValueError('VAR载波条件桥的版本、两轴或字段白名单无效')
    for name in ('source_model_sha256', 'target_model_sha256'):
        value = contract[name]
        if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
            raise ValueError('载波条件桥必须绑定精确的源图与接收图SHA')
    for manifest, task, key in ((source_manifest, 'variance', 'source_model_sha256'),
                                 (acoustic_manifest, 'acoustic', 'target_model_sha256')):
        if manifest is not None:
            accepted = ({'chaosinger.v2.onnx.variance.v4'} if task == 'variance' else
                        {'chaosinger.v2.onnx.acoustic.v4'})
            if (manifest.get('task') != task or manifest.get('interface') not in accepted
                    or manifest.get('files', {}).get('model.onnx') != contract[key]):
                raise ValueError('载波条件桥绑定的实际模型/接口不一致，拒绝套用其它声学模型')
            if task == 'acoustic':
                # v2仍只接收旧身份入口；v3必须明确声明共享身份版本1。
                # 无论版本如何，目标图SHA必须精确匹配，不能沿用旧ACO绑定。
                from deployment.speakers import validate_acoustic_identity_manifest
                validate_acoustic_identity_manifest(manifest)
    return deepcopy(contract)


def build_carrier_contract(source_manifest, acoustic_directory):
    """只读指定既有ACO；公开仅写入图SHA和数值契约，不携带开发路径。"""
    from basics.config import project_path
    from deployment.native import sha256_file
    from deployment.voicebank_config import verify_voicebank_config

    directory = project_path(acoustic_directory, output=True)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        path = directory / name
        if (Path(name).name != name or ':' in name or '/' in name or '\\' in name
                or path.is_symlink() or path.is_junction() or not path.is_file()
                or path.resolve().parent != directory or sha256_file(path) != expected):
            raise ValueError('指定ACO资产缺失、路径非法或SHA不一致')
    verify_voicebank_config(directory, manifest)
    from basics.controls import registration_revision, require_registration_compatible
    require_registration_compatible(manifest.get('controls', {}).get('registration_control'),
        registration_revision(source_manifest.get('controls', {}).get('registration_control')))
    if (any(source_manifest.get(key) != manifest.get(key)
            for key in ('audio', 'languages', 'vocabulary'))
            or source_manifest.get('controls', {}).get('registry_hash')
                != manifest.get('controls', {}).get('registry_hash')
            or not set(source_manifest.get('speakers', {})).intersection(manifest.get('speakers', {}))):
        raise ValueError('载波条件桥不能绑定不同词表、时基、语言或无共用声线的ACO')
    contract = {'revision': 1, 'mode': _MODE, 'state_indices': [10, 11],
        'reference_state': [-1., -1.],
        'source_model_sha256': source_manifest['files']['model.onnx'],
        'target_model_sha256': manifest['files']['model.onnx']}
    return validate_carrier_contract(contract, source_manifest=source_manifest,
                                     acoustic_manifest=manifest)


def acoustic_carrier_state(state, frame_mask, contract):
    """仅复制ACO接收条件；原VAR的19维状态和27项公开输出保持原值。

    颤音仍由完整F0真实进入原ACO及声码器，不删载波、不重新估计音高。
    只在有效帧置换10/11，padding和其它所有轴逐值保持；旧包返回原对象。
    """
    if contract is None:
        return state
    validate_carrier_contract(contract)
    if (not isinstance(state, np.ndarray) or state.dtype != np.float32 or state.ndim != 3
            or state.shape[-1] != 19 or not isinstance(frame_mask, np.ndarray)
            or frame_mask.dtype != np.bool_ or frame_mask.shape != state.shape[:2]
            or not np.isfinite(state).all()):
        raise ValueError('载波条件桥要求真实float32[B,T,19]与布尔有效帧掩码')
    result = state.copy()
    result[..., 10:12] = np.where(frame_mask[..., None], -1., state[..., 10:12])
    return result
