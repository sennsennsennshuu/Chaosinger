"""v3 RMVPE 双轨特征缓存；只写 work 或 data/binary 阶段目录。

训练入口 FrozenFeatureReader 只冻结一次 complete manifest，再按每条记录的
features.data/analysis.data 偏移读取；支持逐次审计或进程内首次验签。源音频、
原始对齐只读；旧 NPZ 协议、旧19状态与非RMVPE F0 缓存全部明确失效。
"""
from __future__ import annotations

from collections.abc import Mapping, Iterable
import hashlib
import io
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
import tempfile
import threading
from typing import Callable

import numpy as np
from filelock import FileLock

from basics.config import prepared_cache_path
from basics.phonemes import (DEFAULT_GLOBAL_PHONEMES, TABLE_NAMES, PHONEME_METADATA_FIELDS,
    validate_vocabulary, phoneme_metadata, vocabulary_size)
from preprocessing.v3_contract import (PROJECT_ROOT, V3Analyzer, canonical_json,
    input_path, load_observation_contract, positive_int, resample_waveform, sha256_file)
from preprocessing.v3_features import ALIGNMENT_KEYS, DYNAMICS_NAMES, MACRO_NAMES, ONSET_FEATURE_NAMES, extract_features, alignment_from_events

FORMAT = 'chaosinger.v3.features.rmvpe.dual.v1'
STORAGE_FORMAT = 'npz_blocks_v1'
DEFAULT_ROOT = 'work/v3_features'
REQUIRED_ARRAYS = frozenset(('schema_version', 'sample_rate', 'hop_size', 'tokens', 'token_durations',
    'mel2ph', 'speaker_id', 'language_id', 'frame_mask', 'note_midi', 'note_rest',
    'note_duration', 'note_phase', 'phone_phase', 'mel', 'f0', 'voiced',
    'physical_targets', 'physical_weights', 'dynamics', 'dynamics_mask',
    'oral_projection', 'oral_polarity', 'oral_mask', 'oral_polarity_mask', 'oral_polarity_weight',
    'onset', 'onset_mask', 'onset_features', 'onset_features_mask',
    'macro_env', 'macro_mask', 'observations', 'observation_mask', 'observation_quality',
    'voiced_mask', 'f0_mask', 'f0_weight', 'f0_source_revision'))

# 基础可听目标与来源网格归 features；所有观察、质量与派生监督归 analysis。
FEATURE_ARRAYS = ALIGNMENT_KEYS | frozenset(('schema_version', 'sample_rate', 'source_sample_rate',
    'hop_size', 'mel', 'waveform', 'f0', 'voiced', 'f0_mask', 'f0_weight', 'voiced_mask',
    'f0_source_revision', 'frame_times_s'))

from preprocessing.dataset_registry import validate_stage, validate_sample_identity
from preprocessing.cache_incremental import (IncrementalCacheMixin, TRANSACTION_FILES,
    binding_fingerprints, recover_transaction)


def _output_path(value) -> Path:
    """目录与固定状态文件都拒绝链接，检查早于加锁和增量事务恢复。"""
    path = prepared_cache_path(value)
    # 锁文件也可能已有链接；必须在 FileLock/SQLite 有机会打开它们之前拒绝。
    for name in ('.writer.lock', '.incremental-transaction.json', *TRANSACTION_FILES):
        child = path / name
        if child.is_symlink() or child.is_junction():
            raise ValueError('缓存状态文件不能含符号链接或 junction')
    return path


def _atomic_write(path: Path, payload: bytes):
    """同目录临时文件 fsync 后原子替换；异常只清本次临时文件。"""
    descriptor, temporary = tempfile.mkstemp(prefix='.v3-', suffix='.tmp', dir=path.parent)
    temp = Path(temporary)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _state_contract():
    from basics.contract import contract
    return contract()


def producer_binding(*, rmvpe_model_path=None, vr_checkpoint='checkpoints/vr/model.pt') -> dict:
    """真实模型、metadata 与生成源码共同绑定；不同配置不能静默续跑。"""
    code = ('preprocessing/v3_contract.py', 'preprocessing/oral_projection.py',
            'preprocessing/v3_features.py', 'preprocessing/v3_cache.py',
            'preprocessing/pipeline.py', 'preprocessing/cache_parallel.py', 'preprocessing/dataset_registry.py',
            'preprocessing/dataset_config.py', 'preprocessing/adapters.py',
            'preprocessing/rmvpe.py', 'basics/contract.py', 'basics/phonemes.py', 'utils/audio.py',
            'preprocessing/cache_incremental.py', 'preprocessing/settings.py', 'preprocessing/neighbors.py')
    graph_binding = {}
    for name in ('analyzer', 'pitch'):
        model = input_path(f'checkpoints/analyzer/{name}.onnx')
        meta = input_path(f'checkpoints/analyzer/{name}_metadata.json')
        document = json.loads(meta.read_bytes())
        actual = sha256_file(model)
        if actual != document['files'][f'{name}.onnx']['sha256']:
            raise ValueError(f'{name} 交付模型 SHA 与 metadata 不匹配')
        graph_binding[name] = {'graph_sha256': actual, 'metadata_sha256': sha256_file(meta)}
    graph_binding['rmvpe'] = _rmvpe_binding(rmvpe_model_path)
    from preprocessing.vr_separator import inspect_vr_checkpoint
    graph_binding['vr'] = inspect_vr_checkpoint(vr_checkpoint)
    return {'producer': {name: sha256_file(input_path(name)) for name in code},
            'models': graph_binding, 'observations': load_observation_contract().audit(),
            'f0_source': 'rmvpe_only_revision1', 'storage_format': STORAGE_FORMAT,
            'feature_math_sha256': _feature_math_identity()}


def _feature_math_identity():
    """分析专属函数可升级，基础对齐函数/DSP一旦变化必须拒绝analysis-only复用。"""
    import ast
    selected = {}
    # 仅分析阈值/VR变化可以复用基础块；重采样、声道混合、RMVPE重网格和
    # 对齐数学中的任何变动都必须使analysis-only失败，不能只绑定两个时钟函数。
    functions = {
        'preprocessing/v3_features.py': ('alignment_from_events', '_clock', '_align_rmvpe'),
        'preprocessing/v3_contract.py': ('resample_waveform',),
        'preprocessing/v3_cache.py': ('_alignment_input', '_mix_channels_to_mono', '_channel_conversion_contract'),
    }
    for name, required in functions.items():
        tree = ast.parse(input_path(name).read_text(encoding='utf-8'))
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name in required]
        if {node.name for node in nodes} != set(required):
            raise ValueError('基础特征数学绑定函数缺失：' + name)
        selected[name] = ast.dump(ast.Module(body=nodes, type_ignores=[]), include_attributes=False)
    return hashlib.sha256(canonical_json(selected).encode('utf-8')).hexdigest()


def _rmvpe_binding(model_path=None):
    """默认PT或显式等价ONNX；reader只核对身份，不实载368MB网络。

    ONNX 同时绑定PT基准、等价回执、两份权重及实际DSP源码。回执准入字段
    与 Mendel 正式提取器一致；推理前仍由 RMVPEExtractor 再做严格校验。
    """
    from preprocessing import rmvpe
    sources = rmvpe.source_files()
    path = rmvpe.DEFAULT_PT if model_path is None else Path(model_path).as_posix()
    if path not in (rmvpe.DEFAULT_PT, rmvpe.DEFAULT_ONNX):
        raise ValueError('RMVPE 配置仅接受指定PT或经等价门禁的指定ONNX，禁止忽略/替代模型')
    model_sha = sha256_file(input_path(path))
    result = {'producer': 'chaosinger.rmvpe.training_f0.v1',
        'backend': 'pt' if path == rmvpe.DEFAULT_PT else 'onnx',
        'model': path, 'model_sha256': model_sha, 'threshold': .03,
        'decoder': 'local_peak_9bins_no_viterbi_no_uv_fill', 'frame_alignment': rmvpe.ALIGNMENT,
        'source_files': sources, 'bound_files': {**sources, path: model_sha}}
    if result['backend'] == 'onnx':
        gate_path = input_path(rmvpe.DEFAULT_EQUIVALENCE)
        evidence = json.loads(gate_path.read_bytes())
        pt_sha = sha256_file(input_path(rmvpe.DEFAULT_PT))
        if (evidence.get('passed') is not True or evidence.get('schema_version') != 3
                or evidence.get('pt_sha256') != pt_sha or evidence.get('onnx_sha256') != model_sha
                or evidence.get('threshold') != .03 or evidence.get('source_files') != sources
                or evidence.get('frame_alignment') != rmvpe.ALIGNMENT
                or evidence.get('same_resample_mel_padding') is not True or not evidence.get('real_recording_cases')):
            raise ValueError('RMVPE ONNX 等价回执与当前PT/ONNX/DSP不一致，禁止静默回退PT')
        receipt_sha = sha256_file(gate_path)
        result['equivalence'] = {'path': rmvpe.DEFAULT_EQUIVALENCE, 'sha256': receipt_sha}
        result['bound_files'].update({rmvpe.DEFAULT_PT: pt_sha, rmvpe.DEFAULT_EQUIVALENCE: receipt_sha})
    return result


def _validate_rmvpe_extractor(extractor, expected):
    actual = extractor.binding
    if any(actual.get(key) != value for key, value in expected.items() if key != 'bound_files'):
        raise ValueError('RMVPE 实际权重/阈值/解码/DSP绑定与正式 producer 不同')


def _producer_snapshot(rmvpe_model_path=None, vr_checkpoint='checkpoints/vr/model.pt'):
    """当前源码、实际权重与 metadata 的一致快照；后续热路径只比较文件身份。"""
    current = producer_binding(rmvpe_model_path=rmvpe_model_path, vr_checkpoint=vr_checkpoint)
    names = [*current['producer']]
    vr = current['models']['vr']
    names.extend(entry['path'] for entry in vr['files'].values())
    names.extend(vr['source_sha256'])
    for role in ('analyzer', 'pitch'):
        names.extend((f'checkpoints/analyzer/{role}.onnx', f'checkpoints/analyzer/{role}_metadata.json'))
    # RMVPE 模块必须公开 path，绑定自身负责校验任何等价模型回执。
    rmvpe = current['models']['rmvpe']
    names.extend(rmvpe.get('bound_files', {}).keys())
    if not rmvpe.get('bound_files'):
        raise ValueError('RMVPE binding 缺少完整 bound_files 路径/SHA 映射')
    before = {name: _file_identity(input_path(name)) for name in names}
    if producer_binding(rmvpe_model_path=rmvpe_model_path, vr_checkpoint=vr_checkpoint) != current:
        raise ValueError('生成源码/分析模型在验签期间发生变化')
    after = {name: _file_identity(input_path(name)) for name in names}
    if before != after:
        raise ValueError('生成源码/分析模型在验签期间发生变化，不能冻结当前标签绑定')
    return current, after


def _validate_reader_binding(document, fixture_binding=None):
    """正式入口默认要求当前 producer；测试夹具必须显式传入带标记的完整绑定。"""
    if fixture_binding is not None:
        if (not isinstance(fixture_binding, Mapping) or not fixture_binding.get('test_only')
                or dict(fixture_binding) != document['binding']):
            raise ValueError('fixture_binding 只接受显式 test_only 测试绑定，不能绕过正式版本门禁')
        return {}
    # 模型身份损坏时在解析路径前拒绝，不能借用默认模型，也不向调用者泄漏嵌套访问异常。
    try:
        models = document['binding']['models']
        pitch_model = models['rmvpe']['model']
        vr_checkpoint = models['vr']['files']['checkpoint']['path']
    except (KeyError, TypeError) as error:
        raise ValueError('v3 缓存与当前 producer 不匹配：缺少 RMVPE/VR 模型绑定') from error
    if not all(isinstance(name, str) and name for name in (pitch_model, vr_checkpoint)):
        raise ValueError('v3 缓存与当前 producer 不匹配：模型路径必须是非空字符串')
    current, identities = _producer_snapshot(pitch_model, vr_checkpoint)
    # 仅冻结读取允许经核对的历史生产版本。写入、增量以及原清单的哈希校验仍用实际身份。
    from preprocessing.cache_compatibility import is_dec10_reader_pair
    previous = document['binding'].get('producer')
    compatible = is_dec10_reader_pair(previous, current['producer'])
    for section, expected in current.items():
        if section == 'producer' and compatible:
            continue
        if document['binding'].get(section) != expected:
            raise ValueError(f'v3 缓存与当前 producer 不匹配：{section}；请重新标注或选择当前版本缓存')
    inference = document['binding'].get('rmvpe_inference')
    if inference is not None:
        expected = current['models']['rmvpe']
        if any(inference.get(k) != value for k, value in expected.items() if k != 'bound_files'):
            raise ValueError('RMVPE实际推理binding_for与当前模型/后端/DSP不同')
        settings = document['binding']['settings']
        if inference.get('target_grid') != {'sample_rate': settings['sample_rate'], 'hop_size': settings['hop_size'], 'frame_origin': 'sample_0'}:
            raise ValueError('RMVPE实际目标帧网格与缓存settings不同')
    # 冻结 reader 也核对词典内容；只比较当时 registry SHA 不足以发现离线改字典。
    dictionaries = document['tables']['dictionary_sha256']
    registry_policy = (document['binding'].get('registry') or {}).get('phoneme_policy')
    if registry_policy is not None and registry_policy.get('dictionary_sha256') != dictionaries:
        raise ValueError('registry binding 与 tables 的词典身份不同')
    for name, expected in dictionaries.items():
        path = input_path(name)
        before = _file_identity(path)
        if path.is_symlink() or sha256_file(path) != expected or _file_identity(path) != before:
            raise ValueError('缓存真实词典身份已变化，必须重建: ' + name)
        identities[name] = before
    reports = (document['binding'].get('registry') or {}).get('auto_reports', {})
    for report in reports.values():
        if report.get('test_only'):
            raise ValueError('正式 reader 禁止测试自动标注绑定；测试必须显式 fixture_binding')
        files = report.get('bound_files')
        if not isinstance(files, dict) or not files:
            raise ValueError('自动标注缓存缺少当前源码/模型绑定')
        for name, expected in files.items():
            path = input_path(name)
            before = _file_identity(path)
            # 自动标注收据还会单独绑定注册器，必须先和旧清单中的同名 SHA 一致。
            # 这里只核对本次代码变更的注册器，其他脚本、模型和字典仍逐字节核验。
            if compatible and name == 'preprocessing/dataset_registry.py' and expected == previous[name]:
                expected = current['producer'][name]
            if path.is_symlink() or path.is_junction() or sha256_file(path) != expected:
                raise ValueError('自动标注缓存与当前 producer 不匹配: ' + name)
            if _file_identity(path) != before:
                raise ValueError('自动标注模型/源码在验签期间改变: ' + name)
            identities[name] = before
    return identities


def _coverage_start():
    from basics.contract import STATE_NAMES
    from preprocessing.oral_projection import ORAL_AXES
    def empty(names):
        return {name: {'nonzero_frames': 0, 'weight_sum': 0., 'supported_items': 0} for name in names}
    return {'schema_version': 3, 'samples': 0, 'total_frames': 0, 'aligned_frames': 0,
        'physical_order': list(STATE_NAMES), 'oral_order': list(ORAL_AXES),
        'physical': empty(STATE_NAMES), 'oral_polarity': empty(ORAL_AXES),
        'interpretation': 'effective_quality_weight_after_alignment_mask_not_calibrated_probability'}


def _coverage_add(report, arrays):
    report['samples'] += 1
    report['total_frames'] += len(arrays['frame_mask'])
    report['aligned_frames'] += int(arrays['frame_mask'].sum())
    for key, field, order in (('physical', 'physical_weights', report['physical_order']),
                              ('oral_polarity', 'oral_polarity_weight', report['oral_order'])):
        weight = np.where(arrays['frame_mask'][:, None], arrays[field], 0).astype(np.float64)
        if not np.isfinite(weight).all() or (weight < 0).any():
            raise ValueError(f'{field} 包含负值或非有限质量权重')
        count, total = (weight > 0).sum(axis=0), weight.sum(axis=0)
        for i, name in enumerate(order):
            report[key][name]['nonzero_frames'] += int(count[i])
            report[key][name]['weight_sum'] += float(total[i])
            report[key][name]['supported_items'] += int(count[i] > 0)


def _coverage_finish(report):
    for key in ('physical', 'oral_polarity'):
        for value in report[key].values():
            value['coverage_ratio'] = value['nonzero_frames'] / max(1, report['total_frames'])
            value['mean_positive_weight'] = value['weight_sum'] / max(1, value['nonzero_frames'])
    return report


def require_supervision_support(report, *, min_nonzero_frames=1, required_physical=None, required_oral=None):
    """正式预检：核心头没有任何可学支持就明确失败；绝不补标签或放松 mask。"""
    positive_int(min_nonzero_frames, 'min_nonzero_frames')
    physical = report['physical_order'] if required_physical is None else tuple(required_physical)
    oral = report['oral_order'] if required_oral is None else tuple(required_oral)
    missing = []
    for group, names in (('physical', physical), ('oral_polarity', oral)):
        for name in names:
            if name not in report[group]:
                raise ValueError(f'未知监督字段：{group}.{name}')
            if report[group][name]['nonzero_frames'] < min_nonzero_frames:
                missing.append(group + '.' + name)
    if missing:
        raise ValueError('正式预检失败，核心头缺少有效监督：' + ', '.join(missing))
    return report


def validate_feature_arrays(arrays: Mapping) -> dict:
    """训练缓存的落盘/读回共用门禁；未知原始观察不会泄漏到有限网络目标。"""
    if not isinstance(arrays, Mapping) or not REQUIRED_ARRAYS <= arrays.keys():
        raise ValueError(f'v3 样本缺少训练字段：{sorted(REQUIRED_ARRAYS - set(arrays))}')
    if any(not isinstance(v, np.ndarray) or v.dtype.hasobject for v in arrays.values()):
        raise ValueError('NPZ 只允许无对象 NumPy 数组，禁止 pickle')
    source_revision = arrays['f0_source_revision']
    if source_revision.shape != () or source_revision.dtype != np.int64 or source_revision.item() != 1:
        raise ValueError('旧 F0 缓存失效：必须是 RMVPE 来源 revision1')
    if any(arrays[k].dtype != np.bool_ or arrays[k].shape != arrays['frame_mask'].shape for k in ('voiced_mask', 'f0_mask')):
        raise ValueError('RMVPE voiced_mask/f0_mask 必须独立为 bool [T]')
    if (arrays['voiced'][~arrays['voiced_mask']].any() or (arrays['f0'][~arrays['f0_mask']] != 0).any()
            or (arrays['f0'][arrays['f0_mask']] <= 0).any() or (arrays['f0_weight'][~arrays['f0_mask']] != 0).any()):
        raise ValueError('RMVPE 未知帧不能有有效 F0/voiced 标签')
    schema = arrays['schema_version']
    if schema.shape != () or schema.dtype != np.int64 or schema.item() != 3:
        raise ValueError('只接受 schema_version=3，不能加载旧缓存')
    if arrays['frame_mask'].dtype != np.bool_ or arrays['frame_mask'].ndim != 1:
        raise ValueError('frame_mask 必须为 bool [T]')
    n = len(arrays['frame_mask'])
    if n == 0:
        raise ValueError('样本没有真实有效帧')
    for name in ('sample_rate', 'hop_size'):
        value = arrays[name]
        if value.shape != () or not np.issubdtype(value.dtype, np.integer) or int(value) <= 0:
            raise ValueError(f'{name} 必须为正整数标量')
    for name in ('tokens', 'token_durations', 'mel2ph'):
        if arrays[name].ndim != 1 or not np.issubdtype(arrays[name].dtype, np.integer):
            raise ValueError(f'{name} 必须为整数一维数组')
    tokens, mapping = arrays['tokens'], arrays['mel2ph']
    if (len(tokens) == 0 or (tokens < 0).any() or mapping.shape != (n,)
            or (mapping < 0).any() or (mapping > len(tokens)).any()
            or arrays['token_durations'].shape != tokens.shape
            or not np.array_equal(arrays['token_durations'], np.bincount(mapping, minlength=len(tokens) + 1)[1:])):
        raise ValueError('tokens/mel2ph/token_durations 没有遵守同一帧映射')
    for name in ('speaker_id', 'language_id'):
        v = arrays[name]
        if v.shape != () or not np.issubdtype(v.dtype, np.integer) or v < 0:
            raise ValueError(f'{name} 必须为非负整数标量')
    vector = ('note_midi', 'note_rest', 'note_duration', 'note_phase', 'phone_phase', 'f0', 'voiced')
    for name in vector:
        if arrays[name].shape != (n,):
            raise ValueError(f'{name} 必须匹配样本帧数')
    for name in ('note_rest', 'voiced'):
        if arrays[name].dtype != np.bool_:
            raise ValueError(f'{name} 必须是 bool')
    widths = {'physical_targets': 32, 'physical_weights': 32, 'dynamics': 3,
        'oral_projection': 4, 'oral_polarity': 4, 'oral_polarity_weight': 4, 'onset': 3, 'onset_features': 4,
        'macro_env': 12, 'observations': 119, 'observation_mask': 119, 'observation_quality': 119}
    for name, width in widths.items():
        if arrays[name].shape != (n, width):
            raise ValueError(f'{name} 需要 [{n},{width}]，禁止旧19维状态混载')
    if arrays['mel'].ndim != 2 or arrays['mel'].shape[0] != n or arrays['mel'].shape[1] <= 0:
        raise ValueError('mel 必须为同帧数的有限二维特征')
    for name, value in arrays.items():
        if name == 'observations':
            continue
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f'{name} 含有非有限网络目标')
    observation_mask = arrays['observation_mask']
    quality = arrays['observation_quality']
    if (observation_mask.dtype != np.bool_ or observation_mask[:, 3:5].any()
            or not np.isnan(arrays['observations'][:, 3:5]).all()
            or (quality[:, 3:5] != 0).any()
            or not np.isfinite(arrays['observations'][observation_mask]).all()
            or not np.isnan(arrays['observations'][~observation_mask]).all()
            or (quality[~observation_mask] != 0).any()):
        raise ValueError('无监督/未知观测必须保持 NaN + False + 零权重')
    if ((arrays['physical_targets'].max(initial=0) > 1 + 1e-6)
            or (arrays['physical_targets'].min(initial=0) < -1 - 1e-6)
            or (arrays['physical_weights'] < 0).any()
            or (arrays['physical_targets'][arrays['physical_weights'] == 0] != 0).any()
            or not np.isin(arrays['oral_polarity'], [-1, 0, 1]).all()):
        raise ValueError('编码物理目标范围、未知占位或三值极性不符')
    for value, mask in (('dynamics', 'dynamics_mask'), ('oral_projection', 'oral_mask'),
                        ('oral_polarity', 'oral_polarity_mask'), ('onset', 'onset_mask'),
                        ('onset_features', 'onset_features_mask'), ('macro_env', 'macro_mask')):
        if arrays[mask].dtype != np.bool_ or arrays[mask].shape != arrays[value].shape:
            raise ValueError(f'{value} 需要同形 bool mask')
    if 'waveform' in arrays:
        if arrays['waveform'].ndim != 1 or len(arrays['waveform']) // int(arrays['hop_size']) != n:
            raise ValueError('原音频与宏观包络帧数不符')
    array_schema = {key: {'shape': list(value.shape), 'dtype': str(value.dtype)} for key, value in arrays.items()}
    return {'num_frames': n, 'num_tokens': len(tokens), 'speaker_id': int(arrays['speaker_id']),
        'language_id': int(arrays['language_id']), 'num_mels': arrays['mel'].shape[1],
        'array_schema_sha256': hashlib.sha256(canonical_json(array_schema).encode('utf-8')).hexdigest()}


def _validate_manifest_stage_binding(document: Mapping):
    """顶层阶段、冻结生成阶段和生成绑定 SHA 必须同时有效，测试绑定也不能例外。

    只验证 binding 的哈希不能保护未包含在 binding 内的顶层字段；因此先比对两处
    dataset_stage，再验证完整 binding SHA。读取与原子提交复用同一入口，防止两端
    合同漂移，也不允许通过重算哈希把阶段冲突变成可读取的缓存。
    """
    stage = validate_stage(document.get('dataset_stage'))
    binding = document.get('binding')
    if not isinstance(binding, Mapping) or binding.get('dataset_stage') != stage:
        raise ValueError('manifest.dataset_stage 与 binding.dataset_stage 阶段不一致')
    expected_sha = hashlib.sha256(canonical_json(binding).encode('utf-8')).hexdigest()
    if document.get('binding_sha256') != expected_sha:
        raise ValueError('manifest 的生成绑定 SHA 不一致')
    return stage


def _read_manifest_file(path: Path) -> dict:
    if path.is_symlink() or path.is_junction():
        raise ValueError('缓存清单不能含符号链接或 junction')
    document = json.loads(path.read_bytes())
    if (document.get('schema_version') != 3 or type(document.get('schema_version')) is not int
            or document.get('format') != FORMAT or document.get('state_contract') != _state_contract()
            or not isinstance(document.get('items'), dict)):
        raise ValueError('拒绝非 v3 独立 manifest 或物理字段顺序不匹配')
    # 身份绑定必须在表和样本读取之前验证，verify=False/fixture_binding 不得绕过。
    _validate_manifest_stage_binding(document)
    if document.get('storage_format') != STORAGE_FORMAT:
        raise ValueError('旧缓存存储协议失效，必须重算 RMVPE 双 data 缓存')
    if document.get('num_items') != len(document['items']):
        raise ValueError('manifest 条目计数不一致')
    if 'core_producer_sha256' in document:
        core, feature = binding_fingerprints(document['binding'], document['tables'])
        if document['core_producer_sha256'] != core or document.get('feature_producer_sha256') != feature:
            raise ValueError('当前 producer 核心/基础生成绑定变化，摘要不一致')
    for uid, entry in document['items'].items():
        if entry.get('item_input_sha256',entry.get('input_sha256')) != entry.get('input_sha256'):
            raise ValueError('单样本输入SHA别名不一致')
        if uid != entry.get('uid'):
            raise ValueError('manifest UID 不一致')
        validate_sample_identity(entry, dataset_stage=document['dataset_stage'])
    tables = validate_tables(document.get('tables'))
    if (document['tables'] != tables
            or any(document.get(k) != tables[k] for k in PHONEME_METADATA_FIELDS)):
        raise ValueError('manifest 缺少完整词表元数据或与 tables 不同；旧缓存必须重建')
    table_path = path.parent / document.get('tables_file', '')
    if table_path.name != 'tables.json' or table_path.parent != path.parent or table_path.is_symlink():
        raise ValueError('清单必须绑定本缓存自己的 tables.json')
    payload = table_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != document.get('tables_sha256'):
        raise ValueError('tables.json SHA256 已变化')
    if json.loads(payload) != {'schema_version': 3, **tables}:
        raise ValueError('清单与 tables.json 的完整 ID 表不同')
    if path.name in ('index_pretrain.json', 'index_finetune.json'):
        _validate_shared_index(path, document)
    return document


def _part_path(root, part, role):
    """两份 data 文件位置固定；拒绝链接、路径别名和不合法字节区间。"""
    if not isinstance(part, Mapping) or part.get('file') != role + '.data':
        raise ValueError('样本必须指向本缓存 features.data/analysis.data')
    if any(type(part.get(k)) is not int for k in ('offset', 'size_bytes')) or part['offset'] < 0 or part['size_bytes'] <= 0:
        raise ValueError('样本 data 字节区间无效')
    path = root / (role + '.data')
    if path.is_symlink() or path.is_junction() or part['offset'] + part['size_bytes'] > path.stat().st_size:
        raise ValueError('样本 data 文件链接/长度不符')
    return path


def _payload_identity(payloads):
    return hashlib.sha256(canonical_json({role: {'sha256': part['sha256'], 'size_bytes': part['size_bytes']}
        for role, part in sorted(payloads.items())}).encode('utf-8')).hexdigest()


def _load_payload(root: Path, entry: Mapping, *, read_part=None, verify=True):
    """解码同一份块字节；普通调用始终强验，冻结 reader 可复用已验证的不变块。

    read_part 仅由持有进程私有只读句柄的 reader 提供；verify=False 只适用于
    该进程已完成 SHA、结构与完整 ID 表校验的条目。NPZ 禁用 pickle、短读及
    解压错误在快路径仍直接报错，绝不伪造数组或静默回退旧缓存。
    """
    payloads = entry.get('payloads')
    if verify and (not isinstance(payloads, Mapping) or set(payloads) != {'features', 'analysis'}
                   or _payload_identity(payloads) != entry.get('sha256')):
        raise ValueError('旧缓存或双 data 样本整体 SHA256 不一致')
    arrays = {}
    for role, part in payloads.items():
        # 写入/增量审计继续走原路径；冻结读取只在首次或 every_read 时检查区间。
        path = _part_path(root, part, role) if verify or read_part is None else None
        if read_part is None:
            with path.open('rb') as handle:
                handle.seek(part['offset'])
                payload = handle.read(part['size_bytes'])
        else:
            payload = read_part(role, part)
        if len(payload) != part['size_bytes']:
            raise ValueError(f'缓存样本 data 块读取不完整：{entry.get("uid")}/{role}')
        if verify and hashlib.sha256(payload).hexdigest() != part.get('sha256'):
            raise ValueError(f'缓存样本 SHA256 损坏：{entry.get("uid")}/{role}')
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            values = {name: archive[name] for name in archive.files}
        if verify and (arrays.keys() & values.keys()
                       or any((name in FEATURE_ARRAYS) != (role == 'features') for name in values)):
            raise ValueError('features/analysis 块出现重复或跨域字段')
        arrays.update(values)
    if verify:
        summary = validate_feature_arrays(arrays)
        if any(summary[name] != entry[name] for name in
               ('num_frames', 'num_tokens', 'array_schema_sha256', 'speaker_id', 'language_id', 'num_mels')):
            raise ValueError('manifest 样本形状/类型与 data 块不一致')
    return arrays


def _reader_root(path):
    """训练只读共享根。写入器仍走 _output_path，不能直接写入共享目录。"""
    base = path.parent.relative_to(PROJECT_ROOT)
    if base == Path('data/binary'):
        if path.name not in ('index_pretrain.json', 'index_finetune.json'):
            raise ValueError('共享目录只能读取阶段索引')
        return prepared_cache_path(base, allow_base=True)
    return _output_path(base)


def _reader_lock(root):
    """共享目录的锁留在 work；旧分目录沿用原有写入器锁和事务恢复。"""
    if root != PROJECT_ROOT / 'data/binary':
        return FileLock(str(root / '.writer.lock'))
    folder = prepared_cache_path('work/data/binary')
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / '.publish.lock'
    if lock.is_symlink() or lock.is_junction():
        raise ValueError('共享缓存锁不能含链接')
    return FileLock(str(lock))


def _validate_shared_index(path, doc):
    """共享存储中的精调索引必须绑定同一批次、同一 ID 表的预训练索引。"""
    stage = doc['dataset_stage']
    if path.name != f'index_{stage}.json' or not doc.get('complete'):
        raise ValueError('共享缓存的索引文件名、封口或阶段不匹配')
    if (doc.get('registry') != doc['binding'].get('registry')
            or doc.get('tables_sha256') != doc['binding'].get('tables_sha256')
            or doc.get('num_frames') != sum(r['num_frames'] for r in doc['items'].values())):
        raise ValueError('索引来源、词表或帧数不匹配')
    if stage == 'finetune':
        parent = (doc.get('registry') or {}).get('parent_tables') or {}
        source = path.with_name('index_pretrain.json')
        if (parent.get('manifest') != 'data/binary/index_pretrain.json'
                or parent.get('tables_file') != 'data/binary/tables.json'
                or parent.get('tables_sha256') != doc['tables_sha256']
                or source.is_symlink() or source.is_junction() or not source.is_file()
                or sha256_file(source) != parent.get('manifest_sha256')):
            raise ValueError('精调索引与当前预训练索引不属于同一批次')
    _verify_storage(path.parent, doc, verify_sha=False)


def load_manifest(path='work/v3_features/manifest.json', *, verify=True, fixture_binding=None) -> dict:
    """训练端只读 API；默认检查所有样本 SHA 与逐轴未知标签门禁。"""
    manifest_path = input_path(path)
    root = _reader_root(manifest_path)
    with _reader_lock(root):
        if root != PROJECT_ROOT / 'data/binary':
            recover_transaction(root)
        document = _read_manifest_file(manifest_path)
        _validate_reader_binding(document, fixture_binding)
        if verify:
            if document.get('complete'):
                _verify_storage(root, document)
            coverage = _coverage_start()
            for uid, entry in document['items'].items():
                if uid != entry.get('uid'):
                    raise ValueError('manifest UID 与条目身份不一致')
                arrays = _load_payload(root, entry)
                _validate_table_ids(arrays, document['tables'])
                _coverage_add(coverage, arrays)
            if document.get('complete') and _coverage_finish(coverage) != document.get('supervision_coverage'):
                raise ValueError('清单覆盖统计与真实样本权重不一致')
    return document


def load_item(manifest_path, uid: str, *, fixture_binding=None) -> dict[str, np.ndarray]:
    """训练端安全读回单个样本；不会创建或修改任何特征文件。"""
    path = input_path(manifest_path)
    root = _reader_root(path)
    with _reader_lock(root):
        if root != PROJECT_ROOT / 'data/binary':
            recover_transaction(root)
        document = _read_manifest_file(path)
        _validate_reader_binding(document, fixture_binding)
        arrays = _load_payload(root, document['items'][uid])
        _validate_table_ids(arrays, document['tables'])
        return arrays


def validate_tables(value):
    """三张完整映射与词表元数据闭合；身份表双射，音素表按等价类共享稠密 ID。

    只有 TABLE_NAMES 是映射表，禁止循环把 vocab_size 或策略列表当成名称表。
    纯调用者三表可显式补默认策略；磁盘 manifest 必须携带并一致绑定全部元数据。
    """
    required, metadata = set(TABLE_NAMES), set(PHONEME_METADATA_FIELDS)
    if (not isinstance(value, Mapping) or not required <= value.keys()
            or set(value) - required - metadata - {'schema_version'}):
        raise ValueError('正式 v3 缓存必须显式提供 vocabulary/speakers/languages 三张 ID 表和合法元数据')
    if 'schema_version' in value and (type(value['schema_version']) is not int or value['schema_version'] != 3):
        raise ValueError('tables 仅接受 schema_version=3')
    result = {}
    for name in ('speakers', 'languages'):
        mapping = value[name]
        if (not isinstance(mapping, Mapping) or not mapping
                or any(not isinstance(k, str) or not k.strip() or k != k.strip()
                       or type(v) is not int or v < 0 for k, v in mapping.items())
                or sorted(mapping.values()) != list(range(len(mapping)))):
            raise ValueError(f'{name} 必须是名称到唯一连续整数 ID 的完整双射映射')
        result[name] = dict(mapping)
    globals_ = value.get('global_phonemes', DEFAULT_GLOBAL_PHONEMES)
    groups = value.get('merged_phoneme_groups', ())
    result['vocabulary'] = validate_vocabulary(value['vocabulary'], globals_, groups)
    unknown = {k.split(':')[0] for k in result['vocabulary'] if ':' in k} - result['languages'].keys()
    if unknown:
        raise ValueError('vocabulary 语言不在完整 languages 表中: ' + repr(sorted(unknown)))
    info = phoneme_metadata(result['vocabulary'], globals_, groups, value.get('dictionary_sha256'))
    if 'vocab_size' in value and (type(value['vocab_size']) is not int or value['vocab_size'] != info['vocab_size']):
        raise ValueError('显式 vocab_size 不等于词表去重 ID 数')
    return {name: result[name] for name in TABLE_NAMES} | info


def read_tables_directory(tables_dir):
    """优先读取完整 tables.json，保留共享策略；分表共存时逐表核对，防止三表串包。"""
    root = input_path(tables_dir)
    combined = root / 'tables.json'
    names = TABLE_NAMES
    if combined.is_file():
        raw = json.loads(combined.read_bytes())
        if not isinstance(raw, dict) or raw.get('schema_version') != 3:
            raise ValueError('--tables-dir 必须为 v3 完整 tables.json')
        if not set(PHONEME_METADATA_FIELDS) <= raw.keys():
            raise ValueError('旧 tables.json 缺少统一音素元数据，必须在新 v3 目录重建')
        tables = validate_tables(raw)
        present = [name for name in names if (root / (name + '.json')).is_file()]
        if present and set(present) != set(names):
            raise ValueError('分表只出现部分文件，不能与 tables.json 混合使用')
        for name in present:
            if json.loads((root / (name + '.json')).read_bytes()) != tables[name]:
                raise ValueError('分表与 tables.json 不一致: ' + name)
        return tables
    # 分表入口用于显式导出资源，仍严格要求新全局裸键；绝不迁移旧 ja:SP 等别名。
    raw = {name: json.loads((root / (name + '.json')).read_bytes()) for name in names}
    meta = root / 'phoneme_metadata.json'
    if meta.is_file():
        info = json.loads(meta.read_bytes())
        if not isinstance(info, dict) or set(info) != set(PHONEME_METADATA_FIELDS):
            raise ValueError('phoneme_metadata.json 必须精确包含音素策略元数据')
        raw.update(info)
    return validate_tables(raw)


def _validate_table_ids(arrays, tables):
    if (not np.isin(arrays['tokens'], list(tables['vocabulary'].values())).all()
            or int(arrays['speaker_id']) not in tables['speakers'].values()
            or int(arrays['language_id']) not in tables['languages'].values()):
        raise ValueError('样本 tokens/speaker_id/language_id 不属于 manifest 完整 ID 表')


def _storage_snapshot(root):
    return {role: {'file': role + '.data', 'size_bytes': (root / (role + '.data')).stat().st_size,
                  'sha256': sha256_file(root / (role + '.data'))} for role in ('features', 'analysis')}


def _verify_storage(root, document, *, verify_sha=True):
    storage = document.get('storage')
    if not isinstance(storage, dict) or set(storage) != {'features', 'analysis'}:
        raise ValueError('封口 manifest 必须绑定两份 data 文件的完整身份')
    for role, value in storage.items():
        if value.get('file') != role + '.data':
            raise ValueError('data 文件名与固定存储协议不符')
        path = root / (role + '.data')
        if path.is_symlink() or path.is_junction() or path.stat().st_size != value.get('size_bytes'):
            raise ValueError('封口 data 文件长度已变化')
        if verify_sha and sha256_file(path) != value.get('sha256'):
            raise ValueError('封口 data 文件 SHA256 已变化')


def _pack_blocks(arrays):
    """沿用正式 NPZ 格式、字段顺序和压缩级别；并行仅改变计算地点。"""
    buffers = {}
    for role in ('features', 'analysis'):
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **{k: v for k, v in sorted(arrays.items()) if (k in FEATURE_ARRAYS) == (role == 'features')})
        buffers[role] = buffer.getvalue()
    return buffers


class V3FeatureCache(IncrementalCacheMixin):
    """双 data 压缩块 + SQLite 事务 + 原子 manifest；提交仅引用已持久写入的块。

    热路径按字节偏移直读，不扫描或解压整库。中断产生的未提交尾部在下一次
    持锁恢复时记账后截断；旧的已提交版本只退休引用，不在热路径重写巨文件。
    JSON 每128项及前2项发布一次快照，封口时绑定两个完整文件的 SHA 和长度。
    """
    def __init__(self, root=DEFAULT_ROOT, *, dataset_stage, binding=None, tables=None,
                 incremental=False, recompute_analysis_only=False):
        self.dataset_stage = validate_stage(dataset_stage)
        self.root = _output_path(root)
        self.tables = validate_tables(tables)
        self.path = self.root / 'manifest.json'
        self.index_path = self.root / 'index.sqlite3'
        self.data_paths = {role: self.root / (role + '.data') for role in ('features', 'analysis')}
        if any(p.is_symlink() or p.is_junction() for p in (self.path, self.index_path, *self.data_paths.values())):
            raise ValueError('缓存清单/索引/data 不能是链接')
        table_payload = (canonical_json({'schema_version': 3, **self.tables}) + '\n').encode('utf-8')
        self.tables_sha256 = hashlib.sha256(table_payload).hexdigest()
        self.binding = producer_binding() if binding is None else json.loads(canonical_json(binding))
        if not isinstance(self.binding, Mapping):
            raise ValueError('缓存生成 binding 必须为映射')
        # 调用方可省略阶段，由唯一 dataset_stage 参数补齐；显式冲突必须失败，不能静默改写。
        if 'dataset_stage' in self.binding and self.binding['dataset_stage'] != self.dataset_stage:
            raise ValueError('缓存写入阶段与 binding.dataset_stage 阶段不一致')
        self.binding = {**self.binding, 'tables_sha256': self.tables_sha256, 'dataset_stage': self.dataset_stage}
        self.binding_sha256 = hashlib.sha256(canonical_json(self.binding).encode('utf-8')).hexdigest()
        self.core_producer_sha256, self.feature_producer_sha256 = binding_fingerprints(self.binding, self.tables)
        # 参数验证完成后才创建缓存根；失败的阶段声明不能留下半成品缓存。
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(self.root / '.writer.lock'))
        with self.lock:
            recover_transaction(self.root)
            if self.path.exists():
                previous = _read_manifest_file(self.path)
                if previous.get('binding_sha256') != self.binding_sha256:
                    if not incremental:
                        raise ValueError('缓存生成器/模型/配置/ID表/阶段绑定变化，请显式incremental或选择新目录')
                    self._upgrade_binding(previous, table_payload, analysis_only=recompute_analysis_only)
            table_path = self.root / 'tables.json'
            if table_path.exists() and table_path.read_bytes() != table_payload:
                raise ValueError('tables.json 已由不同 ID 表占用')
            if not table_path.exists():
                _atomic_write(table_path, table_payload)
            with closing(self._db()) as db:
                version = db.execute('PRAGMA user_version').fetchone()[0]
                if version == 0:
                    if db.execute("SELECT name FROM sqlite_schema WHERE type='table'").fetchone():
                        raise ValueError('索引路径已存在其它数据库')
                    if self.path.exists() and previous['items']:
                        raise ValueError('已有非空清单缺少事务索引，不能猜测已提交进度')
                    if any(p.exists() and p.stat().st_size for p in self.data_paths.values()):
                        raise ValueError('已有非空 data 文件却缺少提交索引，拒绝接管')
                    with db:
                        db.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL) WITHOUT ROWID')
                        db.execute('CREATE TABLE items(uid TEXT PRIMARY KEY,entry TEXT NOT NULL) WITHOUT ROWID')
                        # schema3 是业务合同；SQLite 用户版本4代表新 RMVPE 双 data 格式。
                        db.execute('PRAGMA user_version=4')
                        for key, value in (('binding', self.binding), ('complete', False), ('cleanup', []),
                                           ('coverage', None), ('storage', None), ('committed_ends', {'features': 0, 'analysis': 0})):
                            self._set(db, key, value)
                elif version != 4:
                    raise ValueError('旧索引失效，必须生成新的 RMVPE 双 data 缓存')
                self._check_db(db)
                for path in self.data_paths.values():
                    if not path.exists():
                        if db.execute('SELECT 1 FROM items LIMIT 1').fetchone():
                            raise ValueError('已提交缓存丢失 data 文件')
                        path.touch(exist_ok=False)
                recovered = self._recover_tails(db)
            if not self.path.exists() or recovered:
                self._commit_manifest(self._current())

    def _db(self):
        db = sqlite3.connect(str(self.index_path), timeout=60.)
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA synchronous=FULL')
        return db

    @staticmethod
    def _meta(db, key):
        row = db.execute('SELECT value FROM metadata WHERE key=?', (key,)).fetchone()
        if row is None:
            raise ValueError(f'v3 索引缺少元信息 {key}')
        return json.loads(row[0])

    @staticmethod
    def _set(db, key, value):
        db.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)', (key, canonical_json(value)))

    def _check_db(self, db):
        # 每次事务前复核当前写入器，避免对象阶段或 binding 被修改后追加错误数据块。
        _validate_manifest_stage_binding({'dataset_stage': self.dataset_stage,
            'binding': self.binding, 'binding_sha256': self.binding_sha256})
        if self._meta(db, 'binding') != self.binding:
            raise ValueError('缓存生成器/模型/配置/ID表/阶段绑定变化，禁止续写')

    def _recover_tails(self, db):
        ends = self._meta(db, 'committed_ends')
        cleanup = self._meta(db, 'cleanup')
        pending = []
        for role, end in ends.items():
            size = self.data_paths[role].stat().st_size
            if size < end:
                raise ValueError('data 文件短于已提交事务，缓存已损坏')
            if size > end:
                pending.append((role, end, size))
                cleanup.append({'file': role + '.data', 'offset': end, 'size_bytes': size - end,
                                'reason': 'uncommitted_tail_recovery'})
        if pending:
            # 先持久化恢复记录，再截断已确认没有事务引用的尾部，保留所有提交项。
            with db:
                self._set(db, 'cleanup', cleanup)
            for role, end, _ in pending:
                with self.data_paths[role].open('r+b') as handle:
                    handle.truncate(end)
                    handle.flush()
                    os.fsync(handle.fileno())
        return bool(pending)

    def _current(self):
        with closing(self._db()) as db:
            self._check_db(db)
            return {'schema_version': 3, 'format': FORMAT, 'storage_format': STORAGE_FORMAT,
                'dataset_stage': self.dataset_stage, 'complete': self._meta(db, 'complete'),
                'state_contract': _state_contract(), 'binding': self.binding,
                'core_producer_sha256': self.core_producer_sha256, 'feature_producer_sha256': self.feature_producer_sha256,
                'binding_sha256': self.binding_sha256, 'tables': self.tables,
                **{key: self.tables[key] for key in PHONEME_METADATA_FIELDS},
                'tables_file': 'tables.json', 'tables_sha256': self.tables_sha256,
                'storage': self._meta(db, 'storage'),
                'items': {row[0]: json.loads(row[1]) for row in db.execute('SELECT uid,entry FROM items ORDER BY uid')},
                'cleanup': self._meta(db, 'cleanup'), 'supervision_coverage': self._meta(db, 'coverage'),
                'registry': self.binding.get('registry'),
                'feature_contract': {'dynamics': list(DYNAMICS_NAMES), 'macro_env': list(MACRO_NAMES),
                    'onset_features': list(ONSET_FEATURE_NAMES), 'onset_classes': ['balanced', 'breathy', 'glottal'],
                    'physical_targets': 'STATE_FIELDS_linear_minus_one_to_one_zero_when_weight_zero',
                    'macro_layout': 'subframe_major_4x_pos_neg_magnitude_rms',
                    'observation_dimensions': 119, 'supervised_observation_dimensions': 117,
                    'f0_source': 'rmvpe_only_revision1',
                    'sensor_semantics': 'relative_audio_predicted_descriptors_not_calibrated_anatomy'}}

    def _commit_manifest(self, document):
        # 发布之前验证两处阶段与 SHA，且整份绑定必须属于当前写入器。
        # 即使外部重算了另一阶段的完整哈希，也不能借当前事务提交另一阶段的清单。
        stage = _validate_manifest_stage_binding(document)
        if stage != self.dataset_stage or document['binding_sha256'] != self.binding_sha256:
            raise ValueError('待提交 manifest 与当前缓存写入器的阶段/生成绑定不一致')
        document['num_items'] = len(document['items'])
        document['num_frames'] = sum(e['num_frames'] for e in document['items'].values())
        _atomic_write(self.path, (canonical_json(document) + '\n').encode('utf-8'))

    def begin_run(self, expected_uids):
        expected = list(expected_uids)
        if not expected or len(set(expected)) != len(expected):
            raise ValueError('准备阶段 UID 必须非空且唯一')
        with self.lock, closing(self._db()) as db:
            self._check_db(db)
            with db:
                for key, value in (('complete', False), ('coverage', None), ('storage', None), ('expected_uids', expected)):
                    self._set(db, key, value)
            self._commit_manifest(self._current())

    def get(self, uid: str, *, input_sha256=None):
        with self.lock, closing(self._db()) as db:
            self._check_db(db)
            row = db.execute('SELECT entry FROM items WHERE uid=?', (uid,)).fetchone()
            if row is None:
                return None
            entry = json.loads(row[0])
            if input_sha256 is not None and entry['input_sha256'] != input_sha256:
                return None
            arrays = _load_payload(self.root, entry)
            _validate_table_ids(arrays, self.tables)
            return arrays

    def _store_entry(self, db, entry):
        """唯一逐项提交点；两块写入并逐项验签成功后才执行此事务语句。"""
        db.execute('INSERT OR REPLACE INTO items VALUES(?,?)', (entry['uid'], canonical_json(entry)))

    def put(self, uid: str, arrays: Mapping, *, input_sha256: str, provenance=None,
            split='train', sample_metadata=None, analysis_only=False, feature_input_sha256=None):
        if not isinstance(uid, str) or not uid.strip() or '\0' in uid:
            raise ValueError('uid 必须为非空字符串')
        if not isinstance(input_sha256, str) or len(input_sha256) != 64 or any(c not in '0123456789abcdef' for c in input_sha256):
            raise ValueError('input_sha256 必须为小写 SHA256')
        if split not in ('train', 'valid', 'test'):
            raise ValueError('split 只接受 train/valid/test')
        if sample_metadata is None and self.binding.get('test_only'):
            sample_metadata = {'dataset_name': 'unit_fixture', 'label_mode': 'full_label',
                'quality_tier': 'high' if self.dataset_stage == 'finetune' else 'standard', 'stages': [self.dataset_stage]}
        metadata = validate_sample_identity(sample_metadata, dataset_stage=self.dataset_stage)
        summary = validate_feature_arrays(arrays)
        _validate_table_ids(arrays, self.tables)
        buffers = _pack_blocks(arrays)
        with self.lock, closing(self._db()) as db:
            self._check_db(db)
            # 上次异常可能留下尾部；新事务开始前只恢复未提交字节。
            self._recover_tails(db)
            row = db.execute('SELECT entry FROM items WHERE uid=?', (uid,)).fetchone()
            old = None if row is None else json.loads(row[0])
            if analysis_only and old is None:
                raise ValueError('analysis-only必须引用已有样本')
            if analysis_only and old['payloads']['features']['sha256'] != hashlib.sha256(buffers['features']).hexdigest():
                raise ValueError('analysis-only检测到基础特征变化，禁止重算features')
            payloads = {}
            for role, payload in buffers.items():
                digest = hashlib.sha256(payload).hexdigest()
                old_part = None if old is None else old['payloads'][role]
                if old_part is not None and old_part['sha256'] == digest and old_part['size_bytes'] == len(payload):
                    payloads[role] = old_part
                    continue
                with self.data_paths[role].open('ab') as handle:
                    offset = handle.tell()
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                payloads[role] = {'file': role + '.data', 'offset': offset,
                                  'size_bytes': len(payload), 'sha256': digest}
            entry = {'uid': uid, 'payloads': payloads, 'sha256': _payload_identity(payloads),
                'input_sha256': input_sha256, 'item_input_sha256': input_sha256,
                'feature_input_sha256': feature_input_sha256, 'split': split, **metadata,
                'source_record': (provenance or {}).get('source_record'),
                'provenance': {} if provenance is None else provenance, **summary}
            # G：邻接元数据在manifest顶层可直接索引，避免训练worker重复解析来源字典。
            source = entry.get('source_record') or {}
            for name in ('prev_uid','source_audio','source_start_s','source_end_s'):
                entry[name] = source.get(name)
            canonical_json(entry)
            _load_payload(self.root, entry)
            was_complete = self._meta(db, 'complete')
            with db:
                self._store_entry(db, entry)
                self._set(db, 'committed_ends', {role: path.stat().st_size for role, path in self.data_paths.items()})
                for key in ('coverage', 'storage'):
                    self._set(db, key, None)
                self._set(db, 'complete', False)
                if old and old['sha256'] != entry['sha256']:
                    cleanup = self._meta(db, 'cleanup')
                    retired = {role:part for role,part in old['payloads'].items() if part != payloads[role]}
                    cleanup.append({'uid': uid, 'payloads': retired, 'reason': 'retired_committed_blocks'})
                    self._set(db, 'cleanup', cleanup)
            count = db.execute('SELECT count(*) FROM items').fetchone()[0]
            if count <= 2 or count % 128 == 0 or old is not None or was_complete:
                self._commit_manifest(self._current())
            return entry

    def mark_complete(self, expected_uids: Iterable[str], *, allow_empty=False, verify_workers=0):
        expected = list(expected_uids)
        if (not expected and not allow_empty) or len(set(expected)) != len(expected):
            raise ValueError('输入 UID 必须非空且唯一，不能封口空阶段')
        with self.lock, closing(self._db()) as db:
            self._check_db(db)
            self._recover_tails(db)
            document = self._current()
            if set(document['items']) != set(expected):
                raise ValueError('条目与输入 UID 集合不同，不能忽略多余或缺失样本')
            if verify_workers:
                from preprocessing.cache_parallel import coverage_for_entries
                coverage = coverage_for_entries(self, document, verify_workers)
            else:
                coverage = _coverage_start()
                for entry in document['items'].values():
                    validate_sample_identity(entry, dataset_stage=self.dataset_stage)
                    arrays = _load_payload(self.root, entry)
                    _validate_table_ids(arrays, self.tables)
                    _coverage_add(coverage, arrays)
                coverage = _coverage_finish(coverage)
            storage = _storage_snapshot(self.root)
            with db:
                for key, value in (('complete', True), ('coverage', coverage), ('storage', storage)):
                    self._set(db, key, value)
            document.update(complete=True, supervision_coverage=coverage, storage=storage)
            self._commit_manifest(document)
            return document


def _stat_identity(info):
    """统一路径/句柄的身份表示，保留 POSIX 变更时间与 Windows 创建时间。"""
    # Windows 的部分 Python/文件系统组合在 fstat 中返回无效 ctime，而 stat
    # 仍返回创建时间；两者应统一使用 birthtime，不能因此放弃 inode/长度/时间门禁。
    timestamp = getattr(info, 'st_birthtime_ns', info.st_ctime_ns) if os.name == 'nt' else info.st_ctime_ns
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, timestamp)


def _file_identity(path):
    return _stat_identity(path.stat())


class FrozenFeatureReader:
    """冻结 complete 清单，懒复用每个进程的两个只读句柄；不持有 writer 锁。

    every_read（默认审计）逐次复查文件身份、块 SHA、结构和完整 ID 表。
    once 只用于训练全程不可变的缓存及其绑定源码/模型：每个进程中，每条
    首次读取完整验签，成功后跳过重复 stat/SHA/结构检查。该模式不承诺发现
    已验证条目的后续原地篡改；增删改/紧缩前必须停止消费、关闭 reader，
    操作完成后重新构造，启动时仍严格验证 manifest、表、producer 和文件身份。
    spawn 不传递句柄/锁/已验集合；fork 后也按 PID 重新检查并打开文件。
    返回数组独立拥有内存，close 不影响已交付的样本。
    """

    def __init__(self, manifest_path='work/v3_features/manifest.json', *, verify=True, fixture_binding=None,
                 require_core_support=True, verify_mode='every_read'):
        # 先创建可安全析构的空状态；任何启动门禁失败都不能遗留句柄。
        self._handles = {}
        self._verified_uids = set()
        self._pid = None
        self._io_lock = None
        self._io_locks = {}
        self._closed = False
        self.verify_mode = verify_mode
        self.path = input_path(manifest_path)
        self.root = _reader_root(self.path)
        before = _file_identity(self.path)
        document = load_manifest(manifest_path, verify=verify, fixture_binding=fixture_binding)
        if not document.get('complete'):
            raise ValueError('训练只接受已经完整封口的 v3 特征清单')
        # 正式训练的默认入口必须有可学支持；只报告小样本时显式关闭此门槛。
        # test_only 夹具由独立测试显式选择，不冒充完整可训练语料。
        if require_core_support and fixture_binding is None:
            coverage = document.get('supervision_coverage')
            if not isinstance(coverage, dict):
                raise ValueError('正式预检缺少逐轴监督覆盖统计')
            require_supervision_support(coverage)
        _verify_storage(self.root, document, verify_sha=False)
        self._data_identities = {role: _file_identity(self.root / (role + '.data')) for role in ('features', 'analysis')}
        self.table_path = self.root / 'tables.json'
        self._manifest_identity = _file_identity(self.path)
        self.table_identity = _file_identity(self.table_path)
        if before != self._manifest_identity:
            raise ValueError('冻结期间 manifest 已变化，请重新构造 reader')
        # load_manifest 已在事务恢复后校验表结构与 SHA，但表身份到此处才冻结。
        # 冻结后重读并核对同一摘要，再核对读取前后身份，拒绝中间换表或原地改写。
        # 保持缓存格式/生成绑定不变；这次小表复核仅发生在构造时。
        table_payload = self.table_path.read_bytes()
        if (hashlib.sha256(table_payload).hexdigest() != document['tables_sha256']
                or _file_identity(self.table_path) != self.table_identity):
            raise ValueError('冻结期间 tables.json 已变化，请重新构造 reader')
        self._producer_identities = _validate_reader_binding(document, fixture_binding)
        self.manifest_sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if _file_identity(self.path) != self._manifest_identity:
            raise ValueError('冻结期间 manifest 已变化')
        # checkpoint 应绑定此身份及 split，输入SHA/条目SHA/完整表/生成逻辑均已包含。
        self.identity = hashlib.sha256(canonical_json({'schema_version': 3,
            'manifest_sha256': self.manifest_sha256, 'binding_sha256': document['binding_sha256'],
            'tables_sha256': document['tables_sha256']}).encode('utf-8')).hexdigest()
        self._manifest = document
        self._entries = dict(document['items'])
        self._uids = tuple(self._entries)
        # producer 验签可能耗时；冻结全部身份后再统一复查，拒绝启动期间的改动。
        self._unchanged()

    @property
    def verify_mode(self):
        return self._verify_mode

    @verify_mode.setter
    def verify_mode(self, value):
        """训练装配阶段可选择策略；切换后必须重新逐项验签，不能继承旧豁免。"""
        if not isinstance(value, str) or value not in ('once', 'every_read'):
            raise ValueError('verify_mode 只接受 once 或 every_read')
        # 策略切换与完整读取互斥，不能在旧策略验签到一半时产生新的 once 豁免。
        with self._process_lock():
            if getattr(self, '_verify_mode', None) != value:
                self._verified_uids.clear()
                self._verify_mode = value

    def _process_lock(self):
        """按 PID 懒建线程锁；首次并发只选一个锁，fork 后永不等待父线程的锁。"""
        pid = os.getpid()
        lock = self._io_locks.get(pid)
        if lock is None:
            # dict.setdefault 原子选定同一进程的锁；不能先检查 _pid 再分别创建锁。
            lock = self._io_locks.setdefault(pid, threading.RLock())
            # 新进程只保留自己的锁；已继承的父进程锁可能由不再存在的线程持有。
            self._io_locks = {pid: lock}
        return lock

    def _release_handles(self):
        """释放全部句柄，即使一个 close 失败也继续释放其余句柄并传播首个错误。"""
        handles, self._handles = self._handles, {}
        failure = None
        for handle in handles.values():
            try:
                handle.close()
            except OSError as error:
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure

    def _ensure_process(self):
        """在当前进程锁内重置继承资源，worker 首读才检查冻结身份并打开 data。"""
        if self._closed:
            raise ValueError('冻结缓存 reader 已关闭，请重新构造')
        pid = os.getpid()
        if self._pid != pid:
            self._release_handles()
            self._verified_uids.clear()
            self._pid = None
            self._io_lock = self._process_lock()
            self._unchanged()
            self._pid = pid

    def _read_part(self, role, part):
        """调用方持有进程内锁；非缓冲只读句柄避免吞掉后续真实短读/磁盘错误。"""
        handle = self._handles.get(role)
        if handle is None:
            handle = (self.root / (role + '.data')).open('rb', buffering=0)
            try:
                identity = _stat_identity(os.fstat(handle.fileno()))
                if identity != self._data_identities[role]:
                    raise ValueError('冻结的 data 文件在打开期间已变化')
            except BaseException:
                handle.close()
                raise
            self._handles[role] = handle
        handle.seek(part['offset'])
        return handle.read(part['size_bytes'])

    def close(self):
        """终止本 reader 的生命周期；幂等释放两份 data 句柄及进程内验签集合。"""
        # close 不触发文件验签；fork 子进程销毁时也不能获取父线程遗留的锁。
        with self._process_lock():
            self._closed = True
            self._verified_uids.clear()
            self._release_handles()

    def __enter__(self):
        if self._closed:
            raise ValueError('冻结缓存 reader 已关闭，请重新构造')
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def __del__(self):
        # 显式 close 传播错误；析构只做兜底，兼容启动失败或解释器退出。
        try:
            self._release_handles()
        except Exception:
            pass

    def __getstate__(self):
        """只序列化已冻结的元数据；父进程继续持有自己的资源，不被 pickle 关闭。"""
        with self._process_lock():
            state = self.__dict__.copy()
            state.update(_handles={}, _verified_uids=set(), _pid=None, _io_lock=None, _io_locks={})
            return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._handles = {}
        self._verified_uids = set()
        self._pid = None
        self._io_lock = None
        self._io_locks = {}

    @property
    def manifest(self):
        return json.loads(canonical_json(self._manifest))

    @property
    def entries(self):
        return tuple(json.loads(canonical_json(self._entries[uid])) for uid in self._uids)

    def __len__(self):
        return len(self._uids)

    def _unchanged(self):
        if self.path.is_symlink() or self.table_path.is_symlink():
            raise ValueError('冻结缓存路径已被替换成链接')
        try:
            changed = (_file_identity(self.path) != self._manifest_identity or
                       _file_identity(self.table_path) != self.table_identity)
        except OSError as error:
            raise ValueError('冻结的 manifest/tables 已移动或消失') from error
        if changed:
            raise ValueError('冻结的 manifest/tables 已变化，拒绝继续读取训练数据')
        for role, identity in self._data_identities.items():
            path = self.root / (role + '.data')
            try:
                changed = path.is_symlink() or path.is_junction() or _file_identity(path) != identity
            except OSError as error:
                raise ValueError('冻结的 data 文件已消失') from error
            if changed:
                raise ValueError('冻结的 data 文件已变化，拒绝继续读取训练数据')
        for name, identity in self._producer_identities.items():
            try:
                current = _file_identity(input_path(name))
            except OSError as error:
                raise ValueError(f'冻结的生成源码/模型已消失：{name}') from error
            if current != identity:
                raise ValueError(f'冻结的生成源码/模型/metadata 已变化：{name}')

    def load_entry(self, entry):
        # 初始化、seek/read、策略切换与 close 共用同一个进程锁，首次并发同样安全。
        with self._process_lock():
            self._ensure_process()
            uid = entry.get('uid') if isinstance(entry, Mapping) else entry
            if uid not in self._entries:
                raise KeyError(uid)
            frozen = self._entries[uid]
            if isinstance(entry, Mapping) and dict(entry) != frozen:
                raise ValueError('调用方 entry 与冻结清单不同')
            verify = self.verify_mode == 'every_read' or uid not in self._verified_uids
            try:
                if verify:
                    self._unchanged()
                arrays = _load_payload(self.root, frozen, read_part=self._read_part, verify=verify)
                if verify:
                    _validate_table_ids(arrays, self._manifest['tables'])
                    self._unchanged()
            except Exception:
                # 任意磁盘/解压/验签失败均上抛；重试必须重新完整验证，失败不能记为已验。
                self._verified_uids.discard(uid)
                raise
            if self.verify_mode == 'once':
                self._verified_uids.add(uid)
            return arrays

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            key = self._uids[int(key)]
        return self.load_entry(key)



def audit_supervision(manifest_path, *, require_core_support=False, min_nonzero_frames=1,
                      fixture_binding=None):
    """独立覆盖 gate；两个小样本可只报告，完整正式缓存应要求所有核心头有支持。"""
    reader = FrozenFeatureReader(manifest_path, verify=False, fixture_binding=fixture_binding, require_core_support=False)
    report = _coverage_start()
    for entry in reader.entries:
        _coverage_add(report, reader.load_entry(entry))
    report = _coverage_finish(report)
    if report != reader.manifest.get('supervision_coverage'):
        raise ValueError('实际监督支持与清单统计不一致')
    if require_core_support:
        require_supervision_support(report, min_nonzero_frames=min_nonzero_frames)
    report['reader_identity'] = reader.identity
    report['manifest_sha256'] = reader.manifest_sha256
    report['require_core_support'] = bool(require_core_support)
    return report


def _normalize_channel_policy(value='reject'):
    """未声明只允许单声道；拒绝 None/别名/拼写错误导致的隐式平均。"""
    if not isinstance(value, str) or value not in ('reject', 'mean'):
        raise ValueError('channel_policy 必须显式为 reject 或 mean；省略时为 reject')
    return value


def _channel_conversion_contract(channel_policy, source_channels):
    """建表检查与实际解码共用同一转换契约；等权平均只由显式 mean 授权。

    单声道在 mean/reject 下都保持原幅值；多声道不选择左/右声道、不做峰值
    归一化、不重写原 WAV。契约完整写入 provenance 与 source_record 供复核。
    """
    policy = _normalize_channel_policy(channel_policy)
    channels = positive_int(source_channels, 'source_channels')
    if channels != 1 and policy != 'mean':
        raise ValueError('多声道原录音必须显式声明 channel_policy=mean；缺省/reject 禁止自动混音')
    return {'revision': 1, 'policy': policy, 'source_channels': channels, 'output_channels': 1,
        'operation': 'identity' if channels == 1 else 'equal_weight_arithmetic_mean',
        'weights': [1. / channels] * channels,
        'accumulator_dtype': 'float64' if channels != 1 else 'identity', 'output_dtype': 'float32',
        'processing_order': 'decode_then_mix_then_resample_then_segment'}


def _mix_channels_to_mono(waveform, channel_policy='reject'):
    """对解码出的 [N,C] 等权转单声道；平均在重采样/分段前，返回实际转换契约。

    float64 累加再转 float32，避免多声道加法溢出或不必要的舍入差异；单声道
    直接保留采样值，不重复平均。缺省/reject 遇多声道在任何模型调用前失败。
    """
    wave = np.asarray(waveform)
    if (wave.ndim not in (1, 2) or not len(wave) or not np.issubdtype(wave.dtype, np.floating)
            or not np.isfinite(wave).all() or (wave.ndim == 2 and wave.shape[1] == 0)):
        raise ValueError('声道转换需要非空有限浮点 [N] 或 [N,C] 波形')
    channels = 1 if wave.ndim == 1 else wave.shape[1]
    conversion = _channel_conversion_contract(channel_policy, channels)
    if channels == 1:
        mono = wave if wave.ndim == 1 else wave[:, 0]
    else:
        mono = np.mean(wave, axis=1, dtype=np.float64)
    return np.ascontiguousarray(mono, dtype=np.float32), conversion


def _alignment_input(value):
    """原始对齐可为显式数组映射或 JSON/NPZ 相对路径；只接受基础时轴字段。"""
    source = None
    if isinstance(value, (str, Path)):
        path = input_path(value)
        payload = path.read_bytes()
        source = {'path': str(value).replace('\\', '/'), 'sha256': hashlib.sha256(payload).hexdigest()}
        if path.suffix.casefold() == '.npz':
            with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                mapping = {k: archive[k] for k in archive.files}
        else:
            mapping = json.loads(payload)
    elif isinstance(value, Mapping):
        mapping = value
    else:
        raise ValueError('alignment 需要基础时轴数组映射或只读 JSON/NPZ 路径')
    if not isinstance(mapping, Mapping) or set(mapping) - ALIGNMENT_KEYS:
        raise ValueError('alignment 含旧状态或非基础时轴字段；不允许读取旧扩展标签')
    arrays = {k: np.asarray(v) for k, v in mapping.items()}
    for name, array in arrays.items():
        if array.dtype.hasobject or not (np.issubdtype(array.dtype, np.number) or array.dtype == np.bool_) or not np.isfinite(array).all():
            raise ValueError(f'对齐字段 {name} 不允许对象、字符串或非有限数')
    # 内存数组也按 dtype/shape/bytes 绑定，防止相同 UID 的谱面改动被跳过。
    digest = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        digest.update(canonical_json([name, str(array.dtype), list(array.shape)]).encode('utf-8'))
        digest.update(np.ascontiguousarray(array).tobytes())
    return arrays, {'sha256': digest.hexdigest(), 'source': source}


def _prepare_input(record, dataset_stage, settings, feature_settings):
    """两条生产路径共用一次读入的原始字节、采样率、对齐、策略与样本身份。"""
    import soundfile as sf
    from preprocessing.settings import preprocessing_options as normalize_settings
    item_settings = normalize_settings(settings,record.get('preprocessing',{}))
    if item_settings['vr_checkpoint'] != settings['vr_checkpoint']:
        raise ValueError('所选来源声明不同VR权重，禁止用未绑定的模型生成标签')
    audio_bytes = input_path(record['audio']).read_bytes()
    # 头信息与后续解码来自同一份已哈希字节；恢复命中也要核对实际声道与授权。
    audio_info = sf.info(io.BytesIO(audio_bytes))
    channel_policy = _normalize_channel_policy(record.get('channel_policy', 'reject'))
    conversion = _channel_conversion_contract(channel_policy, audio_info.channels)
    source_record = dict(record['source_record'])
    actual_channels = {'channel_policy': channel_policy, 'source_channels': int(audio_info.channels),
        'source_sample_rate': int(audio_info.samplerate), 'channel_conversion': conversion}
    for key, value in actual_channels.items():
        if key in source_record and source_record[key] != value:
            raise ValueError('source_record 声道/采样率/转换契约与实际原WAV不同: ' + key)
    source_record.update(actual_channels)
    alignment, alignment_identity = _alignment_input(record['alignment'])
    provenance = {'audio': str(record['audio']).replace('\\', '/'),
        'audio_sha256': hashlib.sha256(audio_bytes).hexdigest(), 'alignment': alignment_identity,
        'note_onsets_s': record.get('note_onsets_s'), 'vowel_onsets_s': record.get('vowel_onsets_s'),
        'source_bandlimit_hz': record.get('source_bandlimit_hz'),
        'segment': record.get('segment'), 'source_record': source_record,
        'channel_policy': channel_policy, 'channel_conversion': conversion}
    metadata = validate_sample_identity(record, dataset_stage=dataset_stage)
    split = record.get('split', 'train')
    # 整份CSV/registry哈希用于审计，不参与单行输入绑定；增删其它行不会重算本条。
    item_provenance=json.loads(canonical_json(provenance))
    stable_source=item_provenance['source_record']
    for key in ('registry_sha256','csv_sha256','source_row','auto_label_binding_sha256','source_identity'):
        stable_source.pop(key,None)
    feature_identity=hashlib.sha256(canonical_json({'audio_sha256':provenance['audio_sha256'],
        'alignment':alignment_identity,'channel_policy':channel_policy,'segment':record.get('segment'),
        'source_sample_rate':audio_info.samplerate,'feature_settings':feature_settings}).encode('utf-8')).hexdigest()
    identity = hashlib.sha256(canonical_json({'provenance': item_provenance,
        'settings': item_settings, 'split': split, 'sample_metadata': metadata}).encode('utf-8')).hexdigest()
    return (item_settings, audio_bytes, audio_info, channel_policy, conversion,
            source_record, alignment, provenance, metadata, split, feature_identity, identity)


def _decode_record(record, audio_bytes, audio_info, channel_policy, conversion, sr):
    """解码、混音、重采样及切段始终发生在同一份已验签的原音上。"""
    import soundfile as sf
    # 用已计算 SHA 的同一份字节解码，避免文件在哈希与加载之间变化。
    waveform, source_rate = sf.read(io.BytesIO(audio_bytes), dtype='float32', always_2d=True)
    waveform, decoded_conversion = _mix_channels_to_mono(waveform, channel_policy)
    if decoded_conversion != conversion or source_rate != audio_info.samplerate:
        raise ValueError('原音频头信息与实际解码的声道/采样率不同，拒绝缓存')
    waveform = resample_waveform(waveform, source_rate, sr)
    segment = record.get('segment')
    if segment is not None:
        if segment.get('sample_rate') != sr:
            raise ValueError('原基础对齐的 segment 网格必须与 v3 输出采样率一致')
        start, end = segment['start_sample'], segment['end_sample']
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(waveform):
            raise ValueError('原始 segment 超出真实波形，禁止补齐目标')
        waveform = waveform[start:end]
    return waveform, source_rate


def prepare_cache(records: Iterable[Mapping], output_dir=DEFAULT_ROOT, *, dataset_stage, sample_rate=44100,
                  hop_size=512, analyzer: V3Analyzer | None = None, cpu_threads=2,
                  feature_options: Mapping | None = None, tables: Mapping | None = None,
                  tables_dir: str | None = None, rmvpe_extractor=None, rmvpe_model_path=None, registry_binding=None,
                  vr_separator=None, preprocessing_options=None, incremental=False, remove_datasets=(), remove_uids=(),
                  prune_removed=False, update_datasets=(), recompute_analysis_only=False, compact=False,
                  progress: Callable[[Mapping], None] | None = None, cuda_workers=0) -> dict:
    """只读音频/对齐 -> 可恢复 v3 manifest；不训练、不连接云端。

    records 每项：uid、audio（相对路径）、alignment（基础时轴映射/路径）、
    可选 split/note_onsets_s/vowel_onsets_s/source_bandlimit_hz。串行逐项、并行逐批提交，
    任意后续异常保留先前条目；再次运行逐项验签，输入不变则不再运行 ONNX。
    """
    dataset_stage = validate_stage(dataset_stage)
    sr, hop = positive_int(sample_rate, 'sample_rate'), positive_int(hop_size, 'hop_size')
    from preprocessing.settings import preprocessing_options as normalize_settings
    settings = normalize_settings(preprocessing_options or {})
    options = {} if feature_options is None else dict(feature_options)
    allowed_options = {'include_mel', 'include_waveform'}
    if set(options) - allowed_options or options.get('include_mel') is False:
        raise ValueError('正式训练缓存必须包含 mel，feature_options 只允许 include_mel/include_waveform')
    sequence = list(records)
    if not sequence or any(not isinstance(r, Mapping) or not {'uid', 'audio', 'alignment'} <= r.keys() for r in sequence):
        raise ValueError('records 不能为空且每项必须含 uid/audio/alignment')
    for record in sequence:
        validate_sample_identity(record, dataset_stage=dataset_stage)
        if not isinstance(record.get('source_record'), Mapping):
            raise ValueError('每条 records 必须有显式 source_record 身份绑定')
    # 先校验双写声明一致；不允许仅修改 record.policy 却复用旧 source_record 的授权。
    for record in sequence:
        policy = _normalize_channel_policy(record.get('channel_policy', 'reject'))
        if ('channel_policy' in record['source_record']
                and record['source_record']['channel_policy'] != policy):
            raise ValueError('record 与 source_record 的 channel_policy 声明不一致')
    uids = [r['uid'] for r in sequence]
    if any(not isinstance(uid, str) or not uid.strip() for uid in uids) or len(set(uids)) != len(uids):
        raise ValueError('records UID 必须非空且唯一')
    if tables is not None and tables_dir is not None:
        raise ValueError('tables 与 tables_dir 只选一个显式 ID 表来源')
    if tables_dir is not None:
        tables = read_tables_directory(tables_dir)
        parent_manifest = input_path(Path(tables_dir) / 'manifest.json')
        if dataset_stage == 'finetune':
            if not parent_manifest.is_file():
                raise ValueError('finetune --tables-dir 必须绑定封口 pretrain manifest')
            parent = _read_manifest_file(parent_manifest)
            if not parent.get('complete') or parent['dataset_stage'] != 'pretrain':
                raise ValueError('finetune --tables-dir 只接受封口 pretrain 阶段，禁止阶段混用')
    tables = validate_tables(tables)
    from preprocessing.rmvpe import RMVPEExtractor, DEFAULT_PT, DEFAULT_ONNX
    selected_model = (rmvpe_extractor.binding['model'] if rmvpe_model_path is None and rmvpe_extractor is not None
                      else DEFAULT_PT if rmvpe_model_path is None else Path(rmvpe_model_path).as_posix())
    if selected_model not in (DEFAULT_PT, DEFAULT_ONNX):
        raise ValueError('RMVPE配置路径无效，不允许静默忽略')
    binding = producer_binding(rmvpe_model_path=selected_model, vr_checkpoint=settings['vr_checkpoint'])
    if rmvpe_extractor is not None:
        binding['rmvpe_inference'] = rmvpe_extractor.binding_for(hop, sr)
    elif not binding.get('test_only'):
        binding['rmvpe_inference'] = {k:v for k,v in binding['models']['rmvpe'].items() if k!='bound_files'}
        binding['rmvpe_inference']['target_grid']={'sample_rate':sr,'hop_size':hop,'frame_origin':'sample_0'}
    binding['settings'] = {'sample_rate': sr, 'hop_size': hop, 'feature_options': options,
        'channel_conversion_revision': 1, 'channel_default_policy': 'reject',
        'channel_processing_order': 'decode_then_mix_then_resample_then_segment'}
    # 策略属于数据集身份，切换 mean/reject 必须换输出或重新生成，禁止命中旧缓存。
    # 绑定实际使用的策略集合；逐样本授权另入 input_sha。不能把 UID 集合绑死，
    # 否则同策略从 --limit 小集继续补全时会被错误当作生成器变化。
    binding['channel_policies'] = sorted({_normalize_channel_policy(r.get('channel_policy', 'reject'))
                                          for r in sequence})
    binding['registry'] = registry_binding
    if rmvpe_extractor is not None:
        _validate_rmvpe_extractor(rmvpe_extractor, binding['models']['rmvpe'])
    mutation = bool(incremental or remove_datasets or remove_uids or prune_removed or update_datasets or recompute_analysis_only or compact)
    if type(cuda_workers) is not int or not 0 <= cuda_workers <= 32:
        raise ValueError('cuda_workers 必须为 0 至 32 之间的整数')
    if cuda_workers:
        if (remove_datasets or remove_uids or prune_removed or update_datasets or recompute_analysis_only
                or compact or any(obj is not None for obj in (analyzer, rmvpe_extractor, vr_separator))
                or binding.get('test_only')):
            raise ValueError('CUDA 并行仅用于真实新建、续跑和追加，不支持替换、删除、紧缩或注入模型')
        from preprocessing.cache_parallel import cuda_models, run_parallel
        models = cuda_models(binding, settings, cpu_threads, sr, hop)
    cache = V3FeatureCache(output_dir, dataset_stage=dataset_stage, binding=binding, tables=tables,
        incremental=mutation, recompute_analysis_only=recompute_analysis_only)
    removed=cache.remove(dataset_names=remove_datasets,uids=remove_uids,keep_uids=uids if prune_removed else None) if mutation else []
    existing=set(cache._current()['items'])
    uids=[uid for uid in uids if uid not in removed]
    expected_uids=sorted(existing | set(uids)) if mutation else uids
    if cuda_workers and not existing.issubset(uids):
        raise ValueError('并行追加必须包含全部原有 UID；不能保留本轮未复核的旧数据')
    cache.begin_run(expected_uids)
    generated = reused = copied = 0
    if cuda_workers:
        generated, reused, copied = run_parallel(cache, sequence, settings, models, cuda_workers, progress)
    for record in (() if cuda_workers else sequence):
        if record['uid'] in removed:
            continue
        (item_settings, audio_bytes, audio_info, channel_policy, conversion, source_record,
         alignment, provenance, metadata, split, feature_identity, identity) = _prepare_input(
             record, dataset_stage, settings, binding['settings'])
        old_entry=cache.entry(record['uid']) if recompute_analysis_only else None
        force = record['dataset_name'] in update_datasets or source_record.get('registry_name') in update_datasets
        if not recompute_analysis_only and not force and cache.entry_matches(record['uid'],item_input_sha256=identity):
            reused += 1
        else:
            old_arrays=None
            if recompute_analysis_only:
                if old_entry is None or old_entry.get('feature_input_sha256')!=feature_identity:
                    raise ValueError('analysis-only基础输入/对齐变化，不能复用features')
                old_arrays=cache.get(record['uid'])
            waveform, source_rate = _decode_record(
                record, audio_bytes, audio_info, channel_policy, conversion, sr)
            if analyzer is None:
                analyzer = V3Analyzer(cpu_threads=cpu_threads)
            if hasattr(analyzer, 'binding'):
                for role in ('analyzer', 'pitch'):
                    if role in analyzer.binding and analyzer.binding[role] != binding['models'][role]:
                        raise ValueError('传入 analyzer 的真实模型绑定与 manifest 不同')
            if old_arrays is None:
                if rmvpe_extractor is None:
                    rmvpe_extractor=RMVPEExtractor(selected_model,backend='onnx' if selected_model == DEFAULT_ONNX else 'pt',cpu_threads=cpu_threads)
                _validate_rmvpe_extractor(rmvpe_extractor, binding['models']['rmvpe'])
                f0, voiced = rmvpe_extractor.extract(waveform, sr, len(waveform) // hop, hop, sr)
            else:
                f0,voiced=old_arrays['f0'],old_arrays['voiced']
            rmvpe = {'f0_hz': f0, 'voiced': voiced, 'valid_frames': np.ones(len(f0), bool),
                     'frame_times_s': np.arange(len(f0), dtype=np.float64) * hop / sr}
            if vr_separator is None and not binding.get('test_only'):
                from preprocessing.vr_separator import VRSeparator
                vr_separator=VRSeparator(item_settings['vr_checkpoint'],device=item_settings['vr_device'])
            from preprocessing.oral_projection import OralProjectionConfig
            arrays = extract_features(waveform, sr, analyzer=analyzer, rmvpe=rmvpe, source_sample_rate=source_rate,
                vr_separator=vr_separator, minimum_rms_dbfs=item_settings['minimum_rms_dbfs'],
                oral_config=OralProjectionConfig(min_quality=item_settings['min_observation_quality']),
                mel=None if old_arrays is None else old_arrays['mel'],
                hop_size=hop, alignment=alignment, note_onsets_s=record.get('note_onsets_s'),
                vowel_onsets_s=record.get('vowel_onsets_s'), source_bandlimit_hz=record.get('source_bandlimit_hz'), **options)
            if old_arrays is not None:
                # 强制逐字段复用基础块；VR/分析改动不得偷偷重写波形、Mel或RMVPE。
                for key in FEATURE_ARRAYS:
                    if key in old_arrays:arrays[key]=old_arrays[key]
            cache.put(record['uid'], arrays, input_sha256=identity, provenance=provenance, split=split,
                sample_metadata=metadata,analysis_only=recompute_analysis_only,feature_input_sha256=feature_identity)
            generated += 1
        if progress is not None:
            progress({'uid': record['uid'], 'generated': generated, 'reused': reused, 'total': len(sequence)})
    # 出盘前再次检查同一份词典身份，防止扫描后/推理中改词典得到假封口。
    for name, expected in tables['dictionary_sha256'].items():
        if sha256_file(input_path(name)) != expected:
            raise ValueError('预处理期间词典内容变化，禁止封口: ' + name)
    current = producer_binding(rmvpe_model_path=selected_model,vr_checkpoint=settings['vr_checkpoint'])
    if any(binding.get(key) != value for key, value in current.items()):
        raise ValueError('推理期间实际 producer/模型/DSP 改变，禁止封口；请新目录重算')
    active_uids=sorted(set(cache._current()['items'])) if mutation else uids
    if cuda_workers and progress is not None:
        progress({'phase': 'verify', 'total': len(active_uids)})
    manifest = cache.mark_complete(active_uids, verify_workers=cuda_workers)
    compaction=cache.compact() if compact else None
    return {'schema_version': 3, 'manifest': (Path(output_dir) / 'manifest.json').as_posix(),
            'generated': generated, 'reused': reused, 'copied': copied, 'removed':removed,'compaction':compaction,'num_items': manifest['num_items'],
            'num_frames': manifest['num_frames'], 'binding_sha256': cache.binding_sha256}



def maintain_cache(output_dir, *, dataset_stage, remove_datasets=(), remove_uids=(), compact=False,
                   fixture_binding=None):
    """纯索引维护入口：不扫描CSV、不调用ASR/RMVPE/VR，也不要求原始数据仍在线。

    维护前后独立校验活跃块和文件SHA；允许删除到空集并封口为零项缓存，训练端
    仍由空集准入明确阻断。删除只退休偏移，compact才流式回收死块。
    """
    root = _output_path(output_dir)
    document = load_manifest((root / 'manifest.json').relative_to(PROJECT_ROOT).as_posix(),
                             fixture_binding=fixture_binding)
    if document['dataset_stage'] != validate_stage(dataset_stage):
        raise ValueError('缓存维护不能跨阶段')
    cache = V3FeatureCache(output_dir, dataset_stage=dataset_stage,
                           binding=document['binding'], tables=document['tables'])
    # 跨整个维护操作持有同一可重入锁，读取旧状态和发布新manifest之间不能插入写者。
    with cache.lock:
        removed = cache.remove(dataset_names=remove_datasets, uids=remove_uids)
        current = cache._current()
        manifest = cache.mark_complete(sorted(current['items']), allow_empty=True)
        compaction = cache.compact() if compact else None
    return {'schema_version': 3, 'manifest': (Path(output_dir) / 'manifest.json').as_posix(),
            'dataset_stage': dataset_stage, 'generated': 0, 'reused': manifest['num_items'],
            'removed': removed, 'compaction': compaction, 'num_items': manifest['num_items'],
            'num_frames': manifest['num_frames'], 'model_calls': 0,
            'binding_sha256': cache.binding_sha256}


def prepare_from_base(base_dir, output_dir, *, dataset_stage, dataset_metadata,
                      limit=2, splits=('train', 'valid'), sample_rate=44100, hop_size=512,
                      cpu_threads=2, analyzer=None, rmvpe_extractor=None, progress=None):
    """有界只读迁移：流式读取基础 JSONL 的原录音、原事件与完整三张 ID 表。

    base_dir 没有默认值，仅供显式审计迁移；正式 CLI 只走双根注册。
    仅 train/valid 各一条，不加载452MB整清单，不打开10GB features.data
    或14GB analysis.data。扩展观察经真实 ONNX、F0 经真实 RMVPE 全新计算。
    不把旧模型状态/分析缓存当成新标签。原始对齐的零时长与延音相位保持。
    """
    from contextlib import ExitStack
    validate_sample_identity(dataset_metadata, dataset_stage=dataset_stage)
    positive_int(limit, 'limit')
    base = input_path(base_dir)
    source_root = base.parent.parent
    tables = read_tables_directory(base_dir)
    records = []
    if not splits or any(split not in ('train', 'valid', 'test') for split in splits):
        raise ValueError('splits 必须明确为 train/valid/test')
    with ExitStack() as stack:
        readers = {split: stack.enter_context((base / (split + '.jsonl')).open('rb')) for split in splits}
        while len(records) < limit and readers:
            for split in tuple(readers):
                line = readers[split].readline()
                if not line:
                    del readers[split]
                    continue
                original = json.loads(line)
                metadata = original['metadata']
                segment = metadata['segment']
                if segment['sample_rate'] != sample_rate:
                    raise ValueError('基础谱面的真实采样轴与请求不符，必须显式重建事件网格')
                if original['singer'] not in tables['speakers'] or original['language'] not in tables['languages']:
                    raise ValueError('原清单歌手/语言名称不属于原始完整 ID 表')
                align = alignment_from_events(metadata['phone_events'], metadata['note_events'],
                    num_samples=segment['end_sample'] - segment['start_sample'], vocabulary=tables['vocabulary'],
                    speaker_id=tables['speakers'][original['singer']], language_id=tables['languages'][original['language']],
                    language=original['language'], sample_rate=sample_rate, hop_size=hop_size,
                    time_offset_s=segment['start_sample'] / sample_rate,
                    global_phonemes=tables['global_phonemes'])
                audio = source_root / original['audio']
                audio_relative = Path(os.path.relpath(audio, PROJECT_ROOT)).as_posix()
                records.append({'uid': original['uid'], 'audio': audio_relative, 'alignment': align, **dataset_metadata,
                    'split': split, 'segment': {key: segment[key] for key in ('sample_rate', 'start_sample', 'end_sample')},
                    'source_record': {'manifest': (Path(base_dir) / (split + '.jsonl')).as_posix(),
                        'line_sha256': hashlib.sha256(line).hexdigest()}})
                if len(records) >= limit:
                    break
    if len(records) != limit:
        raise ValueError(f'基础来源不足请求的 {limit} 条真实样本')
    return prepare_cache(records, output_dir, dataset_stage=dataset_stage, sample_rate=sample_rate, hop_size=hop_size,
        cpu_threads=cpu_threads, analyzer=analyzer, rmvpe_extractor=rmvpe_extractor, tables=tables, progress=progress)


prepare = prepare_cache


def main(argv=None):
    """正式命令只接受双根注册与显式 stage；低层 records API 留给审计集成。"""
    from preprocessing.pipeline import main as pipeline_main
    return pipeline_main(argv)


if __name__ == '__main__':
    main()
