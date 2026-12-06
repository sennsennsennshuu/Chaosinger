"""Acoustic 的整句离线条件缓存，与基础特征共用 features.data。

缓存复用 UID 索引 HDF5 协议。嵌入波形可选无损压缩，通过完整回读后才原子发布；
旧实验仍可读取按其配置发布的独立缓存。训练时只读取已计算的条件张量。
"""
from __future__ import annotations

from contextlib import closing, nullcontext
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import uuid

import numpy as np
import torch

from basics.config import PROJECT_ROOT, config_from_dict, project_path
from basics.controls import STATE_DIM, registry_hash, feature_registry_hash, registration_control, registration_revision, require_registration_compatible
from training.data import PreparedDataset, collate_batch, table_fingerprint
from utils.checkpoint import (CheckpointError, contained_path, file_sha256,
                              preserve_rng_state, read_checkpoint, stable_hash)
from utils.indexed_datasets import (IndexedFeatureReader, IndexedFeatureWriter, WAVEFORM_CHUNK_SAMPLES,
                                    WAVEFORM_DEFLATE_LEVELS)
from utils.shared_features import (ACOUSTIC_FOOTER_BYTES, base_feature_identity, feature_layout,
                                  reflink_feature_base, seal_acoustic_region)


CACHE_SCHEMA = 'chaosinger.acoustic_cache.v2'
CONDITION_FIELDS = ('state', 'f0', 'voiced', 'voiced_logits', 'f0_continuous')
CACHED_FIELDS = tuple(f'cached_{name}' for name in CONDITION_FIELDS)
_PREPARE = 'python -m scripts.prepare_training_cache --config configs/acoustic.yaml --device cpu'


def _identity(path):
    # 与正式 .data 读取器使用同一普通文件及重解析点限制。
    from utils.indexed_datasets import _identity as identify
    return identify(os.fspath(path))


def _digest_snapshot(path: str, identity: tuple) -> str:
    """启动预检读取真实摘要；部分文件系统的秒级时间戳不足以识别原地修改。"""
    if _identity(path) != identity:
        raise ValueError('摘要前文件身份已变化')
    digest = file_sha256(Path(path))
    if _identity(path) != identity:
        raise ValueError('摘要期间文件身份已变化')
    return digest


def _digest(path) -> str:
    return _digest_snapshot(os.fspath(path), _identity(path))


def _relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def cache_path(config) -> Path:
    """新训练使用唯一的 features.data；独立路径只由旧配置使用。"""
    if config.training.acoustic_condition_mode == 'embedded':
        return project_path(Path(config.training.prepared_dir) / 'features.data', output=True)
    filename = config.training.acoustic_cache_filename
    if (not isinstance(filename, str) or Path(filename).name != filename
            or Path(filename).suffix != '.data' or any(c in filename for c in '\\/:')
            or filename.casefold() in ('features.data', config.analysis.filename.casefold())):
        raise ValueError('acoustic_cache_filename 必须为独立的 .data 文件名')
    return project_path(Path(config.training.prepared_dir) / filename, output=True)


def _checkpoint_paths(reference):
    """索引与实际 .pt 分别绑定；latest 的同名文件被替换也不能复用旧缓存。"""
    source = contained_path(reference)
    target = source
    if source.suffix.lower() == '.json':
        with source.open(encoding='utf-8') as handle:
            index = json.load(handle)
        name = index.get('checkpoint') if isinstance(index, dict) else None
        if not isinstance(name, str) or Path(name).name != name or any(c in name for c in '\\/:'):
            raise CheckpointError('冻结教师索引中的 checkpoint 文件名无效')
        target = (source.parent / name).resolve()
        if target.parent != source.parent.resolve() or not target.is_relative_to(PROJECT_ROOT):
            raise CheckpointError('冻结教师索引指向项目外或其它目录')
    return source, target


def _weights_digest(weights) -> str:
    """对实际选择的 EMA/model 张量逐字节摘要，不以 latest.json 代替真实权重。"""
    digest = hashlib.sha256()
    for name in sorted(weights):
        value = weights[name].detach().cpu().contiguous()
        if value.layout != torch.strided:
            raise CheckpointError('冻结教师仅支持普通稠密权重')
        header = json.dumps([name, str(value.dtype), list(value.shape)], ensure_ascii=False,
                            separators=(',', ':')).encode('utf-8')
        raw = value.reshape(-1).view(torch.uint8).numpy()
        digest.update(len(header).to_bytes(8, 'big'))
        digest.update(header)
        digest.update(raw.nbytes.to_bytes(8, 'big'))
        digest.update(memoryview(raw))
    return digest.hexdigest()


def _collect_base(config, *, waveform: bool, verified_data=None):
    """只读取现有 manifest/映射/摘要，不调用预处理，也不重建任何基础容器。"""
    base = project_path(config.training.prepared_dir, output=True)
    tables, records, splits, containers = None, {}, {}, {}
    groups, uids = set(), set()
    for split in ('train', 'valid'):
        manifest = base / f'{split}.jsonl'
        before = _identity(manifest)
        with closing(PreparedDataset(manifest)) as dataset:
            if tables is None:
                tables = dataset.tables
            elif dataset.tables != tables:
                raise ValueError('离线缓存的两份清单不能使用不同映射表')
            rows = dataset.records
            current_groups = {row['group'] for row in rows}
            if groups & current_groups:
                raise ValueError('离线缓存拒绝训练/验证 group 泄漏')
            groups.update(current_groups)
            descriptors = []
            for row in rows:
                if row['uid'] in uids:
                    raise ValueError('离线缓存的训练/验证 UID 重复')
                uids.add(row['uid'])
                if row.get('audio_spec') != config.audio:
                    raise ValueError(f'{row["uid"]} 的 audio_spec 与缓存配置不符')
                feature = dataset._feature_store.path(row)
                if _relative(feature) not in containers:
                    # runner 已逐条验过数组并顺序哈希容器时直接复用该次预检的真实摘要。
                    # 独立 CLI/读取入口没有该快照，必须重新哈希，不能仅凭 stat 推测未变。
                    known = (verified_data or {}).get('containers', {}).get(_relative(feature))
                    basis_size, _ = feature_layout(feature)
                    if known is not None and known.get('bytes') != basis_size:
                        raise ValueError('runner 的基础特征区间字节数已变')
                    containers[_relative(feature)] = (dict(known) if known is not None else
                        base_feature_identity(feature))
                descriptors.append({key: row.get(key) for key in (
                    'uid', 'feature', 'feature_index', 'feature_sha256', 'feature_bytes', 'num_frames')})
            records[split] = rows
            splits[split] = {'manifest_sha256': _digest(manifest), 'records': len(rows),
                             'features_sha256': stable_hash(descriptors)}
        if _identity(manifest) != before:
            raise ValueError('建立缓存绑定期间 manifest 发生变化')
    result = {'audio': dict(config.audio), 'registry_hash': feature_registry_hash(),
              'table_fingerprint': table_fingerprint(tables), 'splits': splits, 'containers': containers}
    if waveform:
        from training.split_data import inspect_analysis
        # 保留原观察身份，不把其他编辑者追加的构音载荷变成 Acoustic 的新依赖。
        result['analysis'] = inspect_analysis(config, base, result)
    return result, tables, records


def _sealed_analysis_identity(analysis_path):
    """只接受已封口的 SQLite 主文件，拒绝未计入主文件 SHA 的日志旁文件。"""
    for suffix in ('-wal', '-shm', '-journal'):
        sidecar = analysis_path.with_name(analysis_path.name + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise CheckpointError('跨机录音核验需要已封口且无日志旁文件的 analysis.data')
    return _identity(analysis_path)


def _teacher_description(config, base, tables, *, relocated_analysis=None):
    reference = config.training.variance_checkpoint
    if reference is None:
        raise ValueError('冻结条件缓存需要 training.variance_checkpoint，不能伪造预测条件')
    source, target = _checkpoint_paths(reference)
    before = {path: _identity(path) for path in (source, target)}
    file_hashes = {path: _digest(path) for path in before}
    payload = read_checkpoint(reference)
    teacher = config_from_dict(payload['config'])
    if (teacher.task != 'variance' or teacher.audio != config.audio or payload['step'] < 1
            or payload['registry_hash'] != registry_hash(teacher.model.registration_control_revision)
            or teacher.model.registration_control_revision != config.model.registration_control_revision
            or any(payload[name] != values for name, values in tables.items())):
        raise CheckpointError('冻结 Variance 的任务、时基、registry 或映射表不匹配')
    teacher_data = payload['metadata']['data']
    if (any(teacher_data['splits'][name]['manifest_sha256'] != base['splits'][name]['manifest_sha256']
            for name in ('train', 'valid')) or teacher_data.get('containers') != base['containers']):
        raise CheckpointError('冻结 Variance 与缓存的基础清单、特征或划分不一致')
    if 'analysis' in base:
        shared = {key: value for key, value in (teacher_data.get('analysis') or {}).items() if key != 'articulation'}
        if shared != base['analysis']:
            raise CheckpointError('冻结 Variance 与缓存的原分析观察不同')
    if relocated_analysis is not None:
        analysis_path, analysis_signature = relocated_analysis
        teacher_analysis = teacher_data.get('analysis') or {}
        # 构音教师绑定的是附加后的物理 SHA。没有构音绑定时，旧逻辑身份仅在恰等于实际文件 SHA 时可用。
        expected_sha = (teacher_analysis.get('articulation', {}).get('container_sha256')
                        if teacher.loss.articulation_direction > 0. else teacher_analysis.get('sha256'))
        if (not expected_sha or _sealed_analysis_identity(analysis_path) != analysis_signature
                or _digest_snapshot(os.fspath(analysis_path), analysis_signature) != expected_sha
                or _sealed_analysis_identity(analysis_path) != analysis_signature):
            raise CheckpointError('跨机录音核验需要原冻结教师所绑定的 analysis.data 完整 SHA-256')
    validation = payload.get('validation') or {}
    if validation.get('status') != 'passed':
        from training.async_validation import validate_checkpoint_evidence
        validation = validate_checkpoint_evidence(payload)
    metrics = validation.get('variance', {})
    error = metrics.get('pitch_cents_mae_target_voiced')
    selected = 'ema' if payload['ema'] is not None else 'model'
    probability = teacher.model.voicing_threshold
    if not (validation.get('step') == payload['step'] and validation.get('status') == 'passed'
            and validation.get('voicing_threshold', .5) == probability
            and validation.get('weights') == selected
            and (metrics.get('note_unvoiced_frames') or 0) > 0
            and (metrics.get('note_voiced_frames') or 0) > 0
            and (metrics.get('unvoiced_recall_note') or 0.) >= .1
            and (metrics.get('unvoiced_precision_note') or 0.) >= .3
            and (metrics.get('voiced_recall_note') or 0.) >= .8
            and error is not None and math.isfinite(error) and 0. <= error <= 65.):
        raise CheckpointError('冻结 Variance 未通过同一步、同阈值、同权重的清浊/音高联合准入')
    weights = payload[selected]
    description = {'reference': reference, 'reference_sha256': file_hashes[source],
                   'checkpoint': _relative(target), 'checkpoint_sha256': file_hashes[target],
                   'weights': selected, 'weights_sha256': _weights_digest(weights), 'step': payload['step'],
                   'validation_sha256': stable_hash(validation),
                   # 绑定冻结检查点实际保存的完整配置，而非以后新增训练字段的默认值。
                   # 新增ACO损失默认值不应改变已冻结VAR的身份；真实配置仍由断点内部
                   # 摘要和上方任务/时基/词表/验证门槛逐项校验，不能忽略教师变化。
                   'config_sha256': stable_hash(payload['config']), 'voicing_threshold': probability,
                   'voicing_logit_threshold': math.log(probability / (1. - probability))}
    if any(_identity(path) != identity for path, identity in before.items()):
        raise CheckpointError('读取冻结教师期间检查点发生变化')
    return description, teacher, weights


def _binding(config, *, waveform, verified_data=None, published_analysis=None,
             published_producer_torch=None):
    if config.task != 'acoustic':
        raise ValueError('离线冻结条件仅用于 Acoustic')
    base, tables, records = _collect_base(config, waveform=waveform and published_analysis is None,
                                          verified_data=verified_data)
    if published_analysis is not None:
        base['analysis'] = published_analysis
    if config.training.acoustic_condition_mode == 'embedded' and set(base['containers']) != {
            _relative(cache_path(config))}:
        raise ValueError('Acoustic 必须与 Variance 共用同一份 features.data')
    teacher, _, _ = _teacher_description(config, base, tables)
    # 明确锁定实际预测实现；网络实现变化后旧条件不再冒充当前 predict。
    code = {name: _digest(project_path(name, output=True)) for name in (
        'modules/neural/split.py', 'modules/neural/model.py', 'modules/neural/blocks.py')}
    # inference 描述生成这些不可变数组的生产者，而不是后来读取数组的环境。
    # 新生成缓存必须登记当前 Torch；只读已封口缓存时保留实际生产者版本。
    # 消费者的 Python/Torch/NumPy 由正式断点 metadata.runtime 严格核验，
    # 跨环境续接仍需显式全状态迁移；此处不改教师、源码或任何数组校验。
    producer_torch = str(torch.__version__)
    if published_producer_torch is not None:
        if (not isinstance(published_producer_torch, str)
                or not published_producer_torch.strip()):
            raise ValueError('已封口缓存缺少有效的生产者 Torch 版本')
        producer_torch = published_producer_torch
    binding = {'schema': CACHE_SCHEMA, 'base': base, 'teacher': teacher, 'waveform': waveform,
               'inference': {'precision': 'float32', 'batch_size': 1, 'eval': True,
                             'torch': producer_torch, 'code': code}}
    binding['registration_control'] = registration_control()
    return binding, tables, records


def _validate_arrays(arrays, frames, hop, *, waveform, registration_control_revision=2):
    expected = set(CONDITION_FIELDS) | ({'waveform'} if waveform else set())
    if set(arrays) != expected:
        raise ValueError(f'缓存字段缺失或多余：需要 {sorted(expected)}')
    for name, value in arrays.items():
        shape = ((frames, STATE_DIM) if name == 'state' else
                 (frames * hop,) if name == 'waveform' else (frames,))
        dtype = np.dtype('bool' if name == 'voiced' else 'float32')
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
            raise ValueError(f'缓存 {name} 必须是 {dtype} {shape}')
        if value.dtype.kind == 'f' and not np.isfinite(value).all():
            raise ValueError(f'缓存 {name} 含 NaN/Inf')
    registration_control(registration_control_revision)
    values = arrays['state'][:, 12:16]
    if ((values < 0.) | (values > 1.)).any():
        raise ValueError('缓存独立声区强度必须在[0,1]；不接受NaN/重标数据')
    if ((arrays['f0'] < 0).any() or (arrays['f0_continuous'] <= 0).any()
            or not np.array_equal(arrays['f0'] > 0, arrays['voiced'])
            or not np.array_equal(arrays['f0'][arrays['voiced']], arrays['f0_continuous'][arrays['voiced']])):
        raise ValueError('缓存 F0、连续 F0 与清浊输出不一致')


def _index_key(uid):
    return hashlib.sha256(uid.encode('utf-8')).hexdigest()


def _waveform_storage(level):
    return {'waveform_codec': 'hdf5_shuffle_deflate', 'deflate_level': level,
            'chunk_samples': WAVEFORM_CHUNK_SAMPLES}


def _read_metadata(reader):
    from training.data import _unique_object

    metadata = json.loads(reader.text_attribute('acoustic_cache_metadata'), object_pairs_hook=_unique_object)
    if not isinstance(metadata, dict) or metadata.get('schema') != CACHE_SCHEMA:
        raise ValueError('新正式程序只接受独立声区v2条件缓存，旧缓存不能迁移标签')
    if (not isinstance(metadata, dict) or metadata.get('schema') != CACHE_SCHEMA
            or metadata.get('status') != 'ready' or not isinstance(metadata.get('binding'), dict)
            or metadata.get('binding_sha256') != stable_hash(metadata['binding'])):
        raise ValueError('缓存元数据损坏或未完成')
    require_registration_compatible(metadata['binding'].get('registration_control'))
    level = reader.waveform_deflate
    if level:
        storage = metadata.get('storage')
        # 区段声明、发布元数据与真实波形绑定须同时成立；旧无压缩缓存无需新字段。
        if (metadata['binding'].get('waveform') is not True or not isinstance(storage, dict)
                or type(storage.get('deflate_level')) is not int or storage != _waveform_storage(level)):
            raise ValueError('ACO 波形压缩声明与缓存元数据不符')
    elif 'storage' in metadata:
        raise ValueError('未声明压缩的 ACO 区段不应存在压缩存储元数据')
    return metadata


class AcousticCacheReader:
    """UID 索引、完整性及绑定严格只读；原生 HDF5 句柄由每个进程独立持有。"""

    def __init__(self, path, binding, records, *, verify_index=True, region=None):
        self.path = Path(path)
        self.identity = _identity(path)
        self.binding = binding
        self.records = records
        self.region = region
        self.reader = IndexedFeatureReader(path, region=region, allow_waveform_deflate=region is not None)
        try:
            self.metadata = _read_metadata(self.reader)
            require_registration_compatible(self.metadata['binding'].get('registration_control'),
                registration_revision(binding.get('registration_control')))
            self.execution_compatibility = None
            if self.metadata['binding'] != binding:
                # 新产品只接受精确的新教师/合同/源码身份；不走旧执行兼容白名单，
                # 更不能改缓存标签或旧数组。源码或生产者改变后必须显式重建。
                raise ValueError('独立声区缓存与当前基础数据、教师或源码不匹配；拒绝旧兼容和改标签迁移')
            expected = {row['uid']: row for rows in records.values() for row in rows}
            if self.reader.header['count'] != len(expected) or self.metadata.get('count') != len(expected):
                raise ValueError('离线缓存 UID 数量不完整')
            if verify_index:
                entries = []
                for uid in sorted(expected):
                    info = self.reader.describe(_index_key(uid), uid=uid)
                    entries.append([uid, info['sha256'], info['bytes']])
                if stable_hash(entries) != self.metadata.get('index_sha256'):
                    raise ValueError('离线缓存 UID 索引摘要不匹配')
            if _identity(path) != self.identity:
                raise ValueError('打开离线缓存期间文件发生变化')
        except BaseException:
            self.reader.close()
            raise

    def read(self, row):
        arrays = self.reader.read(_index_key(row['uid']), uid=row['uid'])
        _validate_arrays(arrays, row['num_frames'], self.binding['base']['audio']['hop_size'],
                         waveform=self.binding['waveform'],
                         registration_control_revision=registration_revision(self.binding.get('registration_control')))
        return arrays

    def close(self):
        self.reader.close()


# 缓存的是已经验证的契约及文件身份，不缓存 HDF5 句柄或 GPU 网络。
_CONTRACTS = {}


def _input_signature(config):
    base = project_path(config.training.prepared_dir, output=True)
    paths = [cache_path(config), *(base / f'{name}.json' for name in ('vocabulary', 'speakers', 'languages')),
             base / 'train.jsonl', base / 'valid.jsonl']
    if config.training.variance_checkpoint is None:
        raise ValueError('冻结条件需要 training.variance_checkpoint')
    paths.extend(_checkpoint_paths(config.training.variance_checkpoint))
    return tuple((str(path), _identity(path)) for path in paths)


def _contract(config, *, refresh=False, verified_data=None):
    path = cache_path(config)
    if not path.is_file():
        raise FileNotFoundError(f'缺少离线训练缓存 {_relative(path)}；请先执行：{_PREPARE}')
    signature = _input_signature(config)
    key = (str(path), stable_hash(config.to_dict()), signature)
    saved = _CONTRACTS.get(key)
    if saved is not None and not refresh:
        # 容器和预测实现也必须继续属于同一真实文件快照。
        if all(_identity(name) == identity for name, identity in saved['files']):
            return saved
    embedded = config.training.acoustic_condition_mode == 'embedded'
    region = feature_layout(path)[1] if embedded else None
    if embedded and region is None:
        raise FileNotFoundError(f'{_relative(path)} 缺少已封口的 Acoustic 条件；请先执行：{_PREPARE}')
    with IndexedFeatureReader(path, region=region, allow_waveform_deflate=region is not None) as reader:
        metadata = _read_metadata(reader)
    require_registration_compatible(metadata['binding'].get('registration_control'), config.model.registration_control_revision)
    waveform = metadata['binding'].get('waveform')
    if type(waveform) is not bool or (config.loss.waveform > 0. and not waveform):
        raise ValueError('当前波形损失需要包含真实乐句 waveform 的离线缓存')
    # 只在发布阶段读取 analysis.data 验证原录音。训练时用冻结教师复核同一观察身份。
    stored_base = metadata['binding'].get('base')
    if not isinstance(stored_base, dict):
        raise ValueError('缓存缺少基础数据绑定')
    analysis = stored_base.get('analysis') if embedded and waveform else None
    if embedded and waveform and not isinstance(analysis, dict):
        raise ValueError('共享特征中的波形缺少已绑定的分析观察身份')
    # _read_metadata 已验证 ready、完整 binding 摘要及存储格式；后续 reader
    # 仍验证完整 UID 索引及逐条数组。保留的是该已发布内容的生产记录，
    # 并非使用消费者版本重新生成教师结果后冒充原缓存。
    published_inference = metadata['binding'].get('inference')
    if not isinstance(published_inference, dict):
        raise ValueError('已封口缓存缺少生产者推断记录')
    published_producer_torch = published_inference.get('torch')
    if (not isinstance(published_producer_torch, str)
            or not published_producer_torch.strip()):
        raise ValueError('已封口缓存缺少生产者 Torch 版本')
    binding, tables, records = _binding(config, waveform=waveform, verified_data=verified_data,
        published_analysis=analysis, published_producer_torch=published_producer_torch)
    reader = AcousticCacheReader(path, binding, records, region=region)
    execution_compatibility = reader.execution_compatibility
    reader.close()
    if _input_signature(config) != signature:
        raise ValueError('验证缓存期间输入文件发生变化')
    watched = {str(project_path(name, output=True)) for name in binding['base']['containers']}
    watched.update(str(project_path(name, output=True)) for name in binding['inference']['code'])
    if execution_compatibility is not None:
        # 输入检查 helper 虽不参与 predict，也必须继续属于此次已验收源码。
        # 将兼容实现本身纳入身份监测，避免进程内复用已失效的批准。
        watched.update(str(project_path(name, output=True)) for name in (
            'modules/neural/input_checks.py', 'training/acoustic_cache.py',
            'training/acoustic_cache_execution_identity.py'))
    if waveform and not embedded:
        watched.add(str(project_path(Path(config.training.prepared_dir) / config.analysis.filename, output=True)))
        for name in (config.analysis.analyzer_model, config.analysis.analyzer_metadata,
                     config.analysis.pitch_model, config.analysis.pitch_metadata):
            watched.add(str(project_path(name, output=True)))
    saved = {'binding': binding, 'tables': tables, 'records': records, 'metadata': metadata,
             'execution_compatibility': execution_compatibility,
             'files': tuple((name, _identity(name)) for name in sorted(watched)),
             'identity': signature[0][1], 'path': path, 'region': region}
    # 每个文件保留一个当前版本，避免长期运行进程累积旧词表和清单副本。
    for old in list(_CONTRACTS):
        if old[0] == str(path):
            del _CONTRACTS[old]
    _CONTRACTS[key] = saved
    return saved


def inspect_training_cache(config, data=None, tables=None) -> dict:
    """进入训练或独立检查时重验字节；不能依赖 exFAT 的低精度文件时间。"""
    saved = _contract(config, refresh=True, verified_data=data)
    base = saved['binding']['base']
    if tables is not None and tables != saved['tables']:
        raise ValueError('runner 的固定词表与离线缓存不同')
    if data is not None:
        if (any(data['splits'][split]['manifest_sha256'] != base['splits'][split]['manifest_sha256']
                for split in ('train', 'valid')) or data.get('containers') != base['containers']):
            raise ValueError('runner 的 prepared 快照与离线缓存不同')
    digest = _digest_snapshot(os.fspath(saved['path']), saved['identity'])
    return _cache_receipt(saved['path'], digest, saved['identity'][2], saved['metadata'], saved['binding'])


def _cache_receipt(path, digest, size, metadata, binding):
    result = {'schema': CACHE_SCHEMA, 'path': _relative(path), 'sha256': digest, 'bytes': size,
              'binding_sha256': metadata['binding_sha256'], 'index_sha256': metadata['index_sha256'],
              'count': metadata['count'], 'teacher': dict(binding['teacher']), 'waveform': binding['waveform']}
    if 'storage' in metadata:
        result['storage'] = metadata['storage']
    return result


def open_training_cache(config):
    """Dataset 获取独立只读句柄；所有 worker 都需通过当前文件身份检查。"""
    saved = _contract(config)
    return AcousticCacheReader(saved['path'], saved['binding'], saved['records'], verify_index=False,
                               region=saved['region'])


class CachedVarianceConditions:
    """与教师 predict 的消费接口相同，但实例中不含网络、checkpoint 或设备句柄。"""

    def __init__(self, metadata):
        binding = metadata.get('binding', metadata)
        self.registration_control_revision = registration_revision(binding.get('registration_control'))
        self.voicing_logit_threshold = float(binding['teacher']['voicing_logit_threshold'])
        if not math.isfinite(self.voicing_logit_threshold):
            raise ValueError('缓存清浊阈值必须有限')

    def predict(self, batch):
        mask = batch.get('frame_mask')
        if not isinstance(mask, torch.Tensor) or mask.ndim != 2 or mask.dtype != torch.bool:
            raise ValueError('缓存 provider 需要 bool [B,T] frame_mask')
        result = {}
        for name in CONDITION_FIELDS:
            value = batch.get(f'cached_{name}')
            shape = (*mask.shape, STATE_DIM) if name == 'state' else tuple(mask.shape)
            dtype = torch.bool if name == 'voiced' else torch.float32
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or value.dtype != dtype
                    or value.device != mask.device or value.requires_grad):
                raise ValueError(f'缓存 provider 缺少或收到不兼容的 cached_{name}')
            result[name] = value
        return result


def create_cached_variance_conditions(config, prepared=None):
    """检查缓存与已冻结的训练或独立验证快照一致，不创建教师网络。"""
    if prepared is None:
        inspect_training_cache(config)
        return CachedVarianceConditions(_contract(config)['metadata'])
    data = prepared.metadata['data']
    expected = data.get('acoustic_cache')
    # 旧格式保留原入口的兼容行为。新格式的训练与独立验证必须都有冻结缓存身份。
    if expected is None and config.training.acoustic_condition_mode == 'embedded':
        raise ValueError('Acoustic 快照缺少共享特征的冻结条件身份')
    actual = inspect_training_cache(config, data, prepared.tables)
    if expected is not None and actual != expected:
        raise ValueError('当前冻结条件与训练或验证快照不一致')
    return CachedVarianceConditions({'teacher': actual['teacher']})


def _allocated_bytes(info):
    blocks = getattr(info, 'st_blocks', None)
    return None if blocks is None else blocks * 512


def _check_append_budget(path, offset, base_allocated, max_append_bytes, min_free_bytes, *, stage):
    """按真实文件和同盘可用块检查。reflink 的共享基础块不能算作新增分配。"""
    info = path.stat()
    appended = info.st_size - offset
    allocated = _allocated_bytes(info)
    growth = max(0, allocated - base_allocated) if allocated is not None and base_allocated is not None else None
    free = shutil.disk_usage(path.parent).free
    if max_append_bytes is not None and (appended > max_append_bytes or
                                         (growth is not None and growth > max_append_bytes)):
        raise OSError(errno.ENOSPC, f'{stage}：ACO 追加超过字节上限，逻辑 {appended} B，'
                                   f'分配增长 {growth} B，上限 {max_append_bytes} B')
    if min_free_bytes is not None and free < min_free_bytes:
        raise OSError(errno.ENOSPC, f'{stage}：ACO 发布需保留 {min_free_bytes} B，实盘仅余 {free} B')
    return {'append_bytes': appended, 'allocated_growth_bytes': growth, 'free_bytes': free}


def prepare_training_cache(config, *, device='cpu', waveform=None, replace=False, progress=None,
                           reflink=False, verify_relocated_audio=False, waveform_deflate=0,
                           max_append_bytes=None, min_free_bytes=None):
    """显式离线整句预测、逐项验收、同目录原子发布；失败不产生可消费的半成品。"""
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('准备设备必须为可用的 cpu 或显式 cuda[:index]，不隐式选择 GPU')
    waveform = config.loss.waveform > 0. if waveform is None else waveform
    if type(waveform) is not bool or (config.loss.waveform > 0. and not waveform):
        raise ValueError('启用波形损失时不能省略真实录音缓存')
    from filelock import FileLock

    embedded = config.training.acoustic_condition_mode == 'embedded'
    if type(waveform_deflate) is not int or waveform_deflate not in (0, *WAVEFORM_DEFLATE_LEVELS):
        raise ValueError('--waveform-deflate 只支持 0、1 和 4')
    if waveform_deflate and (not embedded or not waveform):
        raise ValueError('--waveform-deflate 需要 embedded 和真实录音波形')
    if max_append_bytes is not None and (type(max_append_bytes) is not int or max_append_bytes <= ACOUSTIC_FOOTER_BYTES):
        raise ValueError('--max-append-bytes 需要大于尾标字节数的整数')
    if min_free_bytes is not None and (type(min_free_bytes) is not int or min_free_bytes < 0):
        raise ValueError('--min-free-bytes 需要非负整数')
    if (max_append_bytes is not None or min_free_bytes is not None) and not embedded:
        raise ValueError('ACO 追加容量限制仅适用于 embedded')
    if reflink and not embedded:
        raise ValueError('--reflink 仅适用于 embedded 共享缓存')
    if verify_relocated_audio and (not waveform or not embedded):
        raise ValueError('--verify-relocated-audio 需要 embedded 缓存及真实录音波形')
    output = cache_path(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output.with_name(f'{output.name}.acoustic.lock')), timeout=0):
        return _prepare_locked(config, output, device, waveform, replace, progress, reflink,
                               verify_relocated_audio, waveform_deflate, max_append_bytes, min_free_bytes)


def _prepare_locked(config, output, device, waveform, replace, progress, reflink, verify_relocated_audio,
                    waveform_deflate, max_append_bytes, min_free_bytes):
    embedded = config.training.acoustic_condition_mode == 'embedded'
    original = _identity(output) if embedded else None
    already_cached = feature_layout(output)[1] is not None if embedded else output.exists()
    if already_cached and not replace:
        raise FileExistsError('缓存已存在；只有显式 --replace 才可在新版本验收后原子替换')
    guarded = max_append_bytes is not None or min_free_bytes is not None
    if min_free_bytes is not None and shutil.disk_usage(output.parent).free < min_free_bytes:
        raise OSError(errno.ENOSPC, '建立暂存文件前，实盘余量已低于 ACO 保留空间')
    relocated_waveforms = None
    relocated_analysis = None
    if verify_relocated_audio:
        from training.split_data import RelocatedWaveforms

        analysis_path = project_path(Path(config.training.prepared_dir) / config.analysis.filename, output=True)
        analysis_signature = _sealed_analysis_identity(analysis_path)
        relocated_analysis = (analysis_path, analysis_signature)
        relocated_waveforms = RelocatedWaveforms(analysis_signature)
    binding, tables, records = _binding(config, waveform=waveform)
    description, teacher_config, weights = _teacher_description(config, binding['base'], tables,
                                                                 relocated_analysis=relocated_analysis)
    if description != binding['teacher']:
        raise CheckpointError('准备前冻结教师已变化')
    from modules.neural.split import VarianceSinger
    with preserve_rng_state():
        model = VarianceSinger(teacher_config, len(tables['vocabulary']), len(tables['speakers']), len(tables['languages']))
    model.load_state_dict(weights, strict=True)
    model = model.requires_grad_(False).float().to(device).eval()
    del weights
    temporary = output.with_name(f'.{output.name}.{uuid.uuid4().hex}.partial')
    writer = None
    entries, count = [], 0
    try:
        offset = None
        if embedded:
            # 新旧暂存策略均只保留基础区段，并按原绑定核对完整 SHA。
            if reflink:
                copied = reflink_feature_base(output, temporary)
            else:
                with temporary.open('xb') as handle:
                    copied = base_feature_identity(output, copy_to=handle)
            if copied != binding['base']['containers'][_relative(output)]:
                raise ValueError('待发布文件的基础特征与教师绑定不一致')
            offset = copied['bytes']
        base_allocated = None
        if guarded:
            base_allocated = _allocated_bytes(temporary.stat())
            _check_append_budget(temporary, offset, base_allocated, max_append_bytes, min_free_bytes,
                                 stage='追加前')
        # 给尾标保留字节。底层按 HDF5 各次真实写入和扩展检查逻辑上限。
        write_limit = None if max_append_bytes is None else max_append_bytes - ACOUSTIC_FOOTER_BYTES
        writer = IndexedFeatureWriter(temporary, append_at=offset, waveform_deflate=waveform_deflate,
                                      append_limit=write_limit)
        # online 的读取分支复用已有录音签名检查；不让准备器尝试消费自己尚未生成的缓存。
        from copy import deepcopy
        from training.split_data import SplitDataset
        online = deepcopy(config)
        online.training.acoustic_condition_mode = 'online'
        online.loss.waveform = config.loss.waveform if waveform else 0.
        if waveform and online.loss.waveform <= 0.:
            online.loss.waveform = 1.
        for split in ('train', 'valid'):
            manifest = Path(config.training.prepared_dir) / f'{split}.jsonl'
            with closing(SplitDataset(manifest, online, relocated_waveforms=relocated_waveforms)) as dataset:
                if dataset.records != records[split] or dataset.tables != tables:
                    raise ValueError('预测前 prepared 清单或固定表已变化')
                for index, row in enumerate(records[split]):
                    item = dataset[index]
                    batch = {name: value.to(device) if isinstance(value, torch.Tensor) else value
                             for name, value in collate_batch([item]).items()}
                    # 禁止继承调用方 autocast，从而让整句缓存始终采用约定的 FP32。
                    with torch.inference_mode(), torch.autocast(device.type, enabled=False):
                        predicted = model.predict(batch)
                    arrays = {name: predicted[name][0].detach().cpu().numpy().copy() for name in CONDITION_FIELDS}
                    if waveform:
                        arrays['waveform'] = item['waveform'].numpy().copy()
                    _validate_arrays(arrays, row['num_frames'], config.audio['hop_size'], waveform=waveform,
                                     registration_control_revision=config.model.registration_control_revision)
                    mask = batch['frame_mask'][0].cpu().numpy()
                    rest = batch['note_rest'][0].cpu().numpy()
                    expected_voice = (arrays['voiced_logits'] >= description['voicing_logit_threshold']) & mask & ~rest
                    if not np.array_equal(arrays['voiced'], expected_voice):
                        raise ValueError('冻结教师的清浊输出与绑定阈值不符')
                    info = writer.add(_index_key(row['uid']), arrays, uid=row['uid'])
                    if guarded:
                        # add 已 flush。分配增量按同一 inode 的克隆后基线计算；余量看真实文件系统。
                        _check_append_budget(temporary, offset, base_allocated, max_append_bytes, min_free_bytes,
                                             stage='逐句写入')
                    entries.append([row['uid'], info['sha256'], info['bytes']])
                    count += 1
                    if progress is not None:
                        progress(split, row['uid'], count)
        metadata = {'schema': CACHE_SCHEMA, 'status': 'ready', 'binding': binding,
                    'binding_sha256': stable_hash(binding), 'count': count,
                    'index_sha256': stable_hash(sorted(entries)), 'device': str(device)}
        if waveform_deflate:
            metadata['storage'] = _waveform_storage(waveform_deflate)
        writer.set_text_attribute('acoustic_cache_metadata', json.dumps(metadata, ensure_ascii=False,
            sort_keys=True, separators=(',', ':'), allow_nan=False))
        writer.finalize()
        writer = None
        region = None
        if embedded:
            seal_acoustic_region(temporary, offset, max_append_bytes=max_append_bytes)
            if guarded:
                _check_append_budget(temporary, offset, base_allocated, max_append_bytes, min_free_bytes,
                                     stage='封口后')
            region = feature_layout(temporary)[1]
            if base_feature_identity(temporary) != copied:
                raise ValueError('发布前复核发现基础特征发生变化')
        # 封口后按正式 reader 回读每条真实载荷。
        reader = AcousticCacheReader(temporary, binding, records, region=region)
        try:
            for rows in records.values():
                for row in rows:
                    reader.read(row)
        finally:
            reader.close()
        # Windows 的 _commit/fsync 要求可写文件描述符；此时 HDF5 已完全关闭。
        with temporary.open('r+b') as handle:
            os.fsync(handle.fileno())
        physical = _identity(temporary)
        digest = _digest_snapshot(os.fspath(temporary), physical)
        result = _cache_receipt(output, digest, physical[2], metadata, binding)
        if relocated_waveforms is not None:
            verified = relocated_waveforms.verified
            expected_uids = {row['metadata']['segment']['source_uid'] for rows in records.values() for row in rows}
            if verified.keys() != expected_uids:
                raise ValueError('跨机 SHA-256 核验未覆盖全部录音')
            result['recordings_verification'] = {'method': 'source_sha256_and_geometry', 'count': len(verified),
                'sha256': stable_hash([[uid, audio, sha, list(geometry)]
                    for uid, (audio, _, sha, geometry, _) in sorted(verified.items())])}
        # 全量回读可能耗时较长，在发布前再核对输入，拒绝提交过时的缓存。
        after, _, after_records = _binding(config, waveform=waveform)
        if after != binding or after_records != records:
            raise ValueError('准备过程中缓存输入发生变化，拒绝发布')
        publication = nullcontext()
        if embedded:
            from preprocessing.prepare_analysis import _publication_lock

            publication = _publication_lock(output.parent)
        # 发布共享文件时与基础二值化和分析使用同一把锁，避免同时提交两个快照。
        with publication:
            if embedded:
                if _identity(output) != original:
                    raise ValueError('发布前共享 features.data 已被修改，原文件未替换')
            elif output.exists() and not replace:
                raise FileExistsError('发布前已有其它进程生成同名缓存，拒绝覆盖')
            if relocated_waveforms is not None:
                analysis_path, analysis_signature = relocated_analysis
                if _sealed_analysis_identity(analysis_path) != analysis_signature:
                    raise ValueError('发布前原冻结 analysis.data 的文件身份已变化')
                relocated_waveforms.check_unchanged()
            if guarded:
                usage = _check_append_budget(temporary, offset, base_allocated, max_append_bytes, min_free_bytes,
                                             stage='原子发布前')
                result['publication_capacity'] = {**usage, 'max_append_bytes': max_append_bytes,
                                                  'min_free_bytes': min_free_bytes}
            os.replace(temporary, output)
        return result
    finally:
        try:
            if writer is not None:
                writer.close()
        finally:
            temporary.unlink(missing_ok=True)
