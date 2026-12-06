"""冻结父 VAR 的整句状态锚：离线生成一次，训练 worker 只读 HDF5。

缓存保存父 EMA 在其原配置、revision0、FP32 eval 下实际输出的全部十九维。
其中 10/11 仍保留供审计；训练方自行选择 0:10 与 12:19，不在此定义损失。
所有公开路径均为项目相对路径；不扫描旧缓存，不下载模型，不改变正式数据。
"""
from __future__ import annotations

from contextlib import closing
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import platform
import uuid

import numpy as np
import torch

from basics.config import PROJECT_ROOT, config_from_dict
from basics.controls import CATEGORIES, CONTROL_DIM, STATE_DIM, registry_hash, feature_registry_hash, registration_control, registration_revision, require_registration_compatible
from utils.checkpoint import CheckpointError, contained_path, file_sha256, read_checkpoint, stable_hash
from utils.indexed_datasets import IndexedFeatureReader, IndexedFeatureWriter, _identity
from utils.shared_features import base_feature_identity


ANCHOR_SCHEMA = 'chaosinger.variance_state_anchor.v2'
ANCHOR_FIELD = 'variance_state_anchor'
ANCHOR_MASK_FIELD = 'variance_state_anchor_mask'
_METADATA = 'variance_state_anchor_metadata'
_SOURCE_CODE = ('modules/neural/split.py', 'modules/neural/model.py',
                'modules/neural/blocks.py', 'modules/neural/input_checks.py',
                'basics/controls.py', 'training/variance_state_anchor.py')
# 仅复用本进程真实验过 SHA 的普通文件快照，绝不把旧缓存当作新输入。
_VERIFIED_BASES: dict[tuple, dict] = {}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _relative(path):
    return Path(path).relative_to(PROJECT_ROOT).as_posix()


def _key(uid):
    if not isinstance(uid, str) or not uid or '\x00' in uid:
        raise ValueError('状态锚 UID 必须为非空 UTF-8 字符串')
    return hashlib.sha256(uid.encode('utf-8')).hexdigest()


def _sha(value, name):
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in '0123456789abcdef' for char in value)):
        raise ValueError(f'{name} 必须为完整小写 SHA-256')
    return value


def _snapshot(paths):
    return {str(path): _identity(path) for path in set(paths)}


def _unchanged(snapshot):
    for path, signature in snapshot.items():
        if _identity(path) != signature:
            raise ValueError(f'状态锚绑定文件在核验后发生变化：{path}')


def _base_digest(path):
    signature = _identity(path)
    cache_key = (str(path), signature)
    if cache_key not in _VERIFIED_BASES:
        digest = base_feature_identity(path)
        if _identity(path) != signature:
            raise ValueError('基础特征在状态锚摘要期间变化')
        _VERIFIED_BASES[cache_key] = digest
    return dict(_VERIFIED_BASES[cache_key])


def _context(checkpoint):
    """读取父的公共契约并哈希真实数据；不创建网络，也不初始化 CUDA。"""
    from training.acoustic_cache import _checkpoint_paths, _collect_base, _weights_digest

    source, target = _checkpoint_paths(checkpoint)
    parent_snapshot = _snapshot((source, target))
    parent_sha = file_sha256(target)
    payload = read_checkpoint(checkpoint)
    _unchanged(parent_snapshot)
    config = config_from_dict(payload['config'])
    if (config.task != 'variance' or getattr(config.model, 'variance_vibrato_revision', 0) != 0
            or payload['registry_hash'] != registry_hash(config.model.registration_control_revision) or payload['step'] < 1):
        raise CheckpointError('状态锚必须来自已训练的原 revision0 VAR 父；不能用新 revision1 替换教师')
    weights, ema_state = payload.get('ema'), payload.get('ema_state')
    if (not isinstance(weights, dict) or not weights or not isinstance(ema_state, dict)
            or ema_state.get('enabled') is not True
            or ema_state.get('decay') != config.training.ema_decay
            or type(ema_state.get('updates')) is not int or ema_state['updates'] < 1):
        raise CheckpointError('状态锚要求完整且已更新的父 EMA，禁止降级使用 model 权重')
    data = payload['metadata']['data']
    base = contained_path(config.training.prepared_dir)
    manifest_paths = {split: _relative(base / f'{split}.jsonl') for split in ('train', 'valid')}
    expected_containers = data.get('containers')
    if not isinstance(expected_containers, dict) or not expected_containers:
        raise CheckpointError('父 VAR 缺少基础 features.data 内容身份')
    paths = [*(contained_path(path) for path in manifest_paths.values()),
             *(contained_path(path) for path in expected_containers),
             *(base / f'{name}.json' for name in ('vocabulary', 'speakers', 'languages'))]
    watched = {**parent_snapshot, **_snapshot(paths)}
    current, tables, records = _collect_base(config, waveform=False)
    if current['containers'] != expected_containers:
        raise CheckpointError('状态锚数据 features 身份与父 VAR 不符')
    for split in ('train', 'valid'):
        parent_split = data.get('splits', {}).get(split, {})
        actual = current['splits'][split]
        if any(parent_split.get(name) != actual[name] for name in ('manifest_sha256', 'records')):
            raise CheckpointError(f'状态锚 {split} manifest SHA/数量与父 VAR 不符')
        if ('features_sha256' in parent_split
                and parent_split['features_sha256'] != actual['features_sha256']):
            raise CheckpointError(f'状态锚 {split} 特征清单与父 VAR 不符')
    if any(payload[name] != tables[name] for name in tables):
        raise CheckpointError('状态锚固定词表/歌手/语言表与父 VAR 不符')
    table_paths = records['train'][0].get('tables') or {
        name: _relative(base / f'{name}.json') for name in tables}
    watched.update(_snapshot(contained_path(path) for path in table_paths.values()))
    table_files = {name: {'path': path, 'sha256': file_sha256(contained_path(path))}
                   for name, path in table_paths.items()}
    watched.update(_snapshot(contained_path(item['path']) for item in table_files.values()))
    watched.update(_snapshot(contained_path(name) for name in _SOURCE_CODE))
    code = {name: file_sha256(contained_path(name)) for name in _SOURCE_CODE}
    index = {row['uid']: {'frames': row['num_frames'], 'split': split, 'record_sha256': stable_hash(row)}
             for split, rows in records.items() for row in rows}
    binding = {'schema': ANCHOR_SCHEMA, 'parent_sha256': parent_sha,
        'parent': {'checkpoint': _relative(target), 'reference': str(checkpoint),
                   'reference_sha256': file_sha256(source), 'step': payload['step'],
                   'weights': 'ema', 'weights_sha256': _weights_digest(weights),
                   'ema_state': deepcopy(ema_state), 'config_sha256': stable_hash(payload['config']),
                   'variance_vibrato_revision': 0},
        'data': current, 'manifest_paths': manifest_paths, 'table_files': table_files,
        'records': index, 'state_dim': STATE_DIM, 'categories': {k: list(v) for k, v in CATEGORIES.items()},
        'inference': {'precision': 'float32', 'eval': True, 'code': code}}
    binding['registration_control'] = registration_control()
    _unchanged(watched)
    # 只在整个上下文验收后复用此次真实内容摘要；失败的构建不能留下正向证书。
    for path, digest in current['containers'].items():
        physical = contained_path(path)
        _VERIFIED_BASES[(str(physical), watched[str(physical)])] = dict(digest)
    return binding, payload, config, records, watched


def build_variance_anchor_binding(checkpoint):
    """返回独立可 JSON 序列化的当前父/全 train+valid/特征/时基绑定。"""
    return _context(checkpoint)[0]


def _validate_binding(binding):
    if (not isinstance(binding, dict) or binding.get('schema') != ANCHOR_SCHEMA
            or binding.get('state_dim') != 19 or STATE_DIM != 19 or CONTROL_DIM != 12
            or binding.get('categories') != {k: list(v) for k, v in CATEGORIES.items()}):
        raise ValueError('新正式程序只接受独立声区v2状态锚schema及完整十九维顺序，拒绝旧anchors')
    registration_revision(binding.get('registration_control'))
    _sha(binding.get('parent_sha256'), '父 checkpoint SHA')
    parent = binding.get('parent', {})
    if parent.get('weights') != 'ema' or parent.get('variance_vibrato_revision') != 0:
        raise ValueError('状态锚不是原 revision0 父 EMA')
    data = binding.get('data', {})
    audio = data.get('audio', {})
    if (data.get('registry_hash') != feature_registry_hash()
            or any(type(audio.get(name)) is not int or audio[name] < 1 for name in ('sample_rate', 'hop_size'))
            or set(data.get('splits', {})) != {'train', 'valid'} or not data.get('containers')
            or set(binding.get('manifest_paths', {})) != {'train', 'valid'}
            or set(binding.get('table_files', {})) != {'vocabulary', 'speakers', 'languages'}):
        raise ValueError('状态锚缺少完整数据、清单、映射表或音频时基绑定')
    counts = {'train': 0, 'valid': 0}
    records = binding.get('records')
    if not isinstance(records, dict) or not records:
        raise ValueError('状态锚没有完整 UID 索引')
    for uid, entry in records.items():
        _key(uid)
        if (not isinstance(entry, dict) or entry.get('split') not in counts
                or type(entry.get('frames')) is not int or entry['frames'] < 1):
            raise ValueError('状态锚 UID 帧数或划分无效')
        _sha(entry.get('record_sha256'), '状态锚原记录 SHA')
        counts[entry['split']] += 1
    if any(counts[split] != data['splits'][split].get('records') for split in counts):
        raise ValueError('状态锚必须覆盖全 train 和全 valid，不能使用删减子集')


def _verify_live_data(binding):
    """首次打开核对真实源；spawn 继承已验证的 stat，不在每个 worker 重扫大型文件。"""
    from training.data import _unique_object

    expected_rows = binding['records']
    parent_path = contained_path(binding['parent']['checkpoint'])
    paths = [parent_path, *(contained_path(path) for path in binding['manifest_paths'].values()),
             *(contained_path(path) for path in binding['data']['containers']),
             *(contained_path(item['path']) for item in binding['table_files'].values())]
    watched = _snapshot(paths)
    if file_sha256(parent_path) != binding['parent_sha256']:
        raise ValueError('状态锚绑定的冻结父 checkpoint 内容已变化')
    parent = read_checkpoint(binding['parent']['checkpoint'])
    actual = config_from_dict(parent['config']).model.registration_control_revision
    require_registration_compatible(binding.get('registration_control'), actual)
    seen = set()
    for split, path in binding['manifest_paths'].items():
        manifest = contained_path(path)
        if file_sha256(manifest) != binding['data']['splits'][split]['manifest_sha256']:
            raise ValueError(f'状态锚与当前 {split} manifest SHA 不符')
        with manifest.open(encoding='utf-8-sig') as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line, object_pairs_hook=_unique_object)
                uid = row.get('uid')
                expected = expected_rows.get(uid)
                if (uid in seen or expected is None or expected['split'] != split
                        or expected['frames'] != row.get('num_frames')
                        or expected['record_sha256'] != stable_hash(row)
                        or row.get('audio_spec') != binding['data']['audio']):
                    raise ValueError('状态锚与当前逐条 UID/记录/精确帧数/音频时基不符')
                seen.add(uid)
    if seen != set(expected_rows):
        raise ValueError('状态锚 UID 未完整覆盖当前 train+valid')
    for item in binding['table_files'].values():
        if file_sha256(contained_path(item['path'])) != item['sha256']:
            raise ValueError('状态锚固定身份映射表已变化')
    for path, expected in binding['data']['containers'].items():
        if _base_digest(contained_path(path)) != expected:
            raise ValueError('状态锚与当前基础 features.data 内容身份不符')
    _unchanged(watched)
    return watched


def _validate_arrays(arrays, frames, record_sha, *, expected_mask=None, registration_control_revision=2):
    if set(arrays) != {'state', 'frame_mask', 'num_frames', 'record_sha256'}:
        raise ValueError('状态锚字段不完整或多余')
    state, mask = arrays['state'], arrays['frame_mask']
    if (state.dtype != np.dtype('float32') or state.shape != (frames, STATE_DIM)
            or not np.isfinite(state).all()
            or mask.dtype != np.dtype('bool') or mask.shape != (frames,) or not mask.any()
            or arrays['num_frames'].dtype != np.dtype('int64') or arrays['num_frames'].shape != ()
            or int(arrays['num_frames']) != frames
            or arrays['record_sha256'].dtype != np.dtype('uint8')
            or arrays['record_sha256'].shape != (32,)
            or arrays['record_sha256'].tobytes().hex() != record_sha):
        raise ValueError('状态锚的状态、mask、记录身份或精确帧数无效')
    if np.any(state[~mask] != 0.) or np.any(np.abs(state[:, :CONTROL_DIM]) > 1.000002):
        raise ValueError('状态锚无效帧必须为零，连续状态必须保持原归一化范围')
    registration_control(registration_control_revision)
    for start, stop in ((12, 16), (16, 19)):
        values = state[:, start:stop]
        if (np.any(values < 0.) or np.any(values > 1.000002)
                or (start == 16 and not np.allclose(values[mask].sum(-1), 1., atol=2e-6, rtol=2e-6))):
            raise ValueError('状态锚须保留独立[0,1]声区及onset完整概率分布')
    if expected_mask is not None:
        if isinstance(expected_mask, torch.Tensor):
            if expected_mask.device.type != 'cpu' or expected_mask.requires_grad:
                raise ValueError('状态锚逐条 mask 校验要求 CPU、无梯度张量')
            expected_mask = expected_mask.numpy()
        expected_mask = np.asarray(expected_mask)
        if expected_mask.dtype != np.dtype('bool') or not np.array_equal(mask, expected_mask):
            raise ValueError('状态锚与当前条目的真实 frame_mask 不符')


def _data_matches(expected, binding):
    """接收紧凑缓存数据或生产 runner 的逐条 features 元数据，两者须指向同一清单。"""
    actual = binding['data']
    if expected == actual:
        return True
    if (not isinstance(expected, dict) or not {'splits', 'containers'} <= set(expected)
            or expected['containers'] != actual['containers']
            or set(expected['splits']) != {'train', 'valid'}):
        return False
    if any(name in expected and expected[name] != actual.get(name)
           for name in ('audio', 'registry_hash', 'table_fingerprint')):
        return False
    for split, wanted in expected['splits'].items():
        current = actual['splits'][split]
        if (not isinstance(wanted, dict)
                or any(wanted.get(name) != current[name] for name in ('manifest_sha256', 'records'))
                or ('manifest' in wanted and wanted['manifest'] != binding['manifest_paths'][split])
                or ('features_sha256' in wanted and wanted['features_sha256'] != current['features_sha256'])):
            return False
        if 'features' in wanted:
            try:
                descriptors = [{'uid': row['uid'], 'feature': row['feature'],
                    'feature_index': row['feature_index'], 'feature_sha256': row['sha256'],
                    'feature_bytes': row['bytes'], 'num_frames': row['frames']}
                    for row in wanted['features']]
            except (KeyError, TypeError):
                return False
            if stable_hash(descriptors) != current['features_sha256']:
                return False
    return True


class VarianceStateAnchorReader:
    """懒开、只读、pickle/spawn 安全；get 默认返回独立 float32[T,19]。

expected_data 可传 build_variance_anchor_binding(...)["data"]，也支持父 checkpoint
metadata.data 的完整 splits/containers 子契约。即使不传，首次读取也验真实清单及特征。
"""

    def __init__(self, path, expected_parent_sha=None, expected_data=None, *, expected_binding=None, expected_registration_revision=None):
        if isinstance(expected_parent_sha, dict):
            if expected_binding is not None:
                raise ValueError('状态锚期望绑定重复传入')
            expected_binding, expected_parent_sha = expected_parent_sha, None
        if expected_parent_sha is not None:
            _sha(expected_parent_sha, '期望父 SHA')
        self.path = _relative(contained_path(path))
        if Path(self.path).suffix != '.data':
            raise ValueError('状态锚只能读取明确指定的独立 .data 文件')
        self.identity = _identity(contained_path(self.path))
        self.expected_parent_sha = expected_parent_sha
        self.expected_data = deepcopy(expected_data)
        self.expected_binding = deepcopy(expected_binding)
        self.expected_registration_revision = expected_registration_revision
        self._reader = None
        self._metadata = None
        self._watched = {}
        self._pid = None
        self._closed = False

    def _ensure(self):
        if self._closed:
            raise ValueError('状态锚 reader 已关闭')
        path = contained_path(self.path)
        if _identity(path) != self.identity:
            raise ValueError('状态锚在训练期间被替换，拒绝沿用旧句柄或切换旧缓存')
        _unchanged(self._watched)
        if self._pid == os.getpid() and self._reader is not None:
            return self._reader
        if self._reader is not None:
            self._reader.close()
        reader = IndexedFeatureReader(path)
        try:
            from training.data import _unique_object
            metadata = json.loads(reader.text_attribute(_METADATA), object_pairs_hook=_unique_object)
            if not isinstance(metadata, dict):
                raise ValueError('状态锚元数据必须为唯一键 JSON 对象')
            binding = metadata.get('binding')
            _validate_binding(binding)
            if self.expected_registration_revision is not None:
                require_registration_compatible(binding.get('registration_control'), self.expected_registration_revision)
            if (metadata.get('schema') != ANCHOR_SCHEMA or metadata.get('status') != 'ready'
                    or metadata.get('binding_sha256') != stable_hash(binding)
                    or metadata.get('parent_sha256') != binding['parent_sha256']
                    or metadata.get('index_sha256') != stable_hash(metadata.get('index'))
                    or set(metadata.get('index', {})) != set(binding['records'])
                    or metadata.get('count') != len(binding['records'])
                    or reader.header['count'] != len(binding['records'])):
                raise ValueError('状态锚尚未完整封口或元数据/索引摘要无效')
            if self.expected_parent_sha is not None and binding['parent_sha256'] != self.expected_parent_sha:
                raise ValueError('状态锚父 checkpoint SHA 不匹配')
            if self.expected_binding is not None and binding != self.expected_binding:
                raise ValueError('状态锚与期望父/数据/实现完整绑定不匹配')
            if self.expected_data is not None and not _data_matches(self.expected_data, binding):
                raise ValueError('状态锚与期望数据绑定不匹配')
            if self._metadata is None:
                watched = _verify_live_data(binding)
                for uid, entry in metadata['index'].items():
                    info = reader.describe(_key(uid), uid=uid)
                    if entry != {'sha256': info['sha256'], 'bytes': info['bytes']}:
                        raise ValueError('状态锚 UID 索引与封口载荷摘要不符')
                self._watched = watched
                self._metadata = metadata
            elif metadata != self._metadata:
                raise ValueError('状态锚元数据在 worker 重开时变化')
            self._reader, self._pid = reader, os.getpid()
            return reader
        except BaseException:
            reader.close()
            raise

    @property
    def metadata(self):
        """返回独立副本，主线可核对 parent_sha256/binding/data/全量覆盖数量。"""
        self._ensure()
        return deepcopy(self._metadata)

    def get_entry(self, uid, frames, *, record=None, frame_mask=None, as_tensor=False):
        """审计接口同时返回 mask 和类别；所有数组均独立，禁止截短或补齐冒充匹配。"""
        reader = self._ensure()
        entry = self._metadata['binding']['records'].get(uid)
        if (type(frames) is not int or frames < 1 or entry is None or entry['frames'] != frames):
            raise ValueError(f'状态锚 UID 不存在或精确帧数不符：{uid!r}/{frames!r}')
        if record is not None and (not isinstance(record, dict) or record.get('uid') != uid
                                  or stable_hash(record) != entry['record_sha256']):
            raise ValueError('状态锚逐条 manifest 身份不符')
        arrays = reader.read(_key(uid), uid=uid, checksum=self._metadata['index'][uid]['sha256'])
        _validate_arrays(arrays, frames, entry['record_sha256'], expected_mask=frame_mask,
                         registration_control_revision=registration_revision(self._metadata['binding'].get('registration_control')))
        values = {'state': arrays['state'], 'frame_mask': arrays['frame_mask'],
                  'registration': arrays['state'][:, 12:16].copy(), 'onset': arrays['state'][:, 16:19].copy()}
        _unchanged(self._watched)
        return {name: torch.from_numpy(value) for name, value in values.items()} if as_tensor else values

    def get(self, uid, frames, *, record=None, frame_mask=None, as_tensor=False):
        return self.get_entry(uid, frames, record=record, frame_mask=frame_mask, as_tensor=as_tensor)['state']

    def item_fields(self, record, *, frame_mask):
        """直接供主线 Dataset wrapper.__getitem__ 使用，并逐条核对真实 mask。"""
        values = self.get_entry(record['uid'], record['num_frames'], record=record,
                                frame_mask=frame_mask, as_tensor=True)
        result = {ANCHOR_FIELD: values['state'], ANCHOR_MASK_FIELD: values['frame_mask']}
        result['registration_control'] = registration_control()
        return result

    def close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        self._pid = None
        self._closed = True

    def __getstate__(self):
        # 只序列化普通元数据、stat 和配置；绝不把 h5py 句柄送入 spawn。
        return {**self.__dict__, '_reader': None, '_pid': None}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if hasattr(self, '_reader'):
            self.close()


def collate_variance_state_anchor(items):
    """原正式 collator 加状态锚 padding，可直接包入 CollateTransport。"""
    from training.split_data import collate_split_batch

    batch = collate_split_batch(items)
    present = [ANCHOR_FIELD in item for item in items]
    if not all(present):
        raise ValueError('状态锚 collator 要求每条样本都有 variance_state_anchor')
    maximum = int(batch['frame_lengths'].max())
    state = torch.zeros((len(items), maximum, STATE_DIM), dtype=torch.float32)
    mask = torch.zeros((len(items), maximum), dtype=torch.bool)
    for i, item in enumerate(items):
        values = item[ANCHOR_FIELD]
        expected_mask = item['frame_mask']
        anchor_mask = item.get(ANCHOR_MASK_FIELD, expected_mask)
        frames = int(batch['frame_lengths'][i])
        if (not isinstance(values, torch.Tensor) or values.device.type != 'cpu'
                or values.requires_grad or values.dtype != torch.float32 or values.shape != (frames, STATE_DIM)
                or not isinstance(anchor_mask, torch.Tensor) or anchor_mask.dtype != torch.bool
                or anchor_mask.device.type != 'cpu' or anchor_mask.shape != (frames,)
                or not torch.equal(anchor_mask, expected_mask) or not bool(torch.isfinite(values).all())):
            raise ValueError('状态锚 collator 收到错误的状态形状、帧数、mask、dtype 或梯度')
        state[i, :frames] = values
        mask[i, :frames] = anchor_mask
    if not torch.equal(mask, batch['frame_mask']):
        raise ValueError('状态锚 padding mask 与正式批次 mask 不一致')
    batch[ANCHOR_FIELD], batch[ANCHOR_MASK_FIELD] = state, mask
    return batch


def open_variance_state_anchor(config):
    """Dataset 构造时一次预检；训练期间没有教师前向，也不逐步哈希大型输入。"""
    if config.task != 'variance' or getattr(config.loss, 'variance_state_anchor', 0.) <= 0.:
        return None
    path = getattr(config.training, 'variance_state_anchor_path', None)
    if not isinstance(path, str) or not path.strip():
        raise ValueError('VAR variance_state_anchor 权重大于零时必须设置 training.variance_state_anchor_path')
    reader = VarianceStateAnchorReader(path, expected_registration_revision=config.model.registration_control_revision)
    try:
        metadata = reader.metadata
        binding = metadata['binding']
        base = contained_path(config.training.prepared_dir)
        manifests = {split: _relative(base / f'{split}.jsonl') for split in ('train', 'valid')}
        if binding['manifest_paths'] != manifests or binding['data']['audio'] != config.audio:
            raise ValueError('训练状态锚与当前 prepared_dir 清单或音频时基不一致')
        # 普通暖启另验声明的父 SHA。研究 runner 没有 finetune 配置时，仍已验证缓存
        # 内记录的原父实际文件 SHA；不能因新模型配置 revision1 而把教师换成新模型。
        parent = getattr(config.training, 'finetune_ckpt_path', None)
        if parent:
            from training.acoustic_cache import _checkpoint_paths
            source, target = _checkpoint_paths(parent)
            watched = _snapshot((source, target))
            if file_sha256(target) != binding['parent_sha256']:
                raise ValueError('训练暖启父与状态锚冻结父 SHA 不同')
            _unchanged(watched)
        return reader
    except BaseException:
        reader.close()
        raise


def _reject_aliases(output, paths):
    for source in paths:
        source = Path(source)
        if output == source or (output.exists() and source.exists() and os.path.samefile(output, source)):
            raise ValueError('状态锚输出不能覆盖或硬链接别名到父模型、源码或正式数据')


def prepare_variance_state_anchor(checkpoint, out, *, device='cpu', workers=4, replace=False, progress=None):
    """CPU 限一线程避免宿主过订阅；CUDA 不改变父 FP32 预测和线程策略。"""
    previous_threads = torch.get_num_threads()
    if device == 'cpu':
        torch.set_num_threads(1)
    try:
        return _prepare_variance_state_anchor(checkpoint, out, device=device, workers=workers,
                                              replace=replace, progress=progress)
    finally:
        if device == 'cpu':
            torch.set_num_threads(previous_threads)


def _prepare_variance_state_anchor(checkpoint, out, *, device='cpu', workers=4, replace=False, progress=None):
    """全量原划分、原 sampler、原 transport；全验通过后才原子提交独立 .data。"""
    if device not in ('cpu', 'cuda') or type(workers) is not int or not 0 <= workers <= 32:
        raise ValueError('设备只允许 cpu/cuda；workers 必须为 0..32 的整数')
    if type(replace) is not bool:
        raise ValueError('replace 必须为 bool')
    output = contained_path(out)
    if output.suffix != '.data':
        raise ValueError('--out 必须为项目相对的独立 .data 文件')
    binding, payload, config, records, watched = _context(checkpoint)
    _validate_binding(binding)
    analysis = contained_path(Path(config.training.prepared_dir) / config.analysis.filename)
    protected = [*watched, analysis]
    _reject_aliases(output, protected)
    before_output = _identity(output) if output.exists() else None
    if before_output is not None and not replace:
        raise FileExistsError('状态锚输出已存在；不会读取它作为 fallback，请另选路径或显式 --replace')
    if not analysis.is_file():
        raise FileNotFoundError('原 SplitDataset 需要父 VAR 对应的 analysis.data')
    watched.update(_snapshot((analysis,)))
    target_device = torch.device(device)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('显式请求 CUDA，但当前设备不可用；不降级为 CPU')
    from modules.neural.split import VarianceSinger
    from torch.utils.data import DataLoader
    from training.batch_transport import CollateTransport, transfer_batch
    from training.runner import FrameBatchSampler, _validate_weights, _seed_worker
    from training.split_data import SplitDataset, collate_split_batch

    tables = {name: payload[name] for name in ('vocabulary', 'speakers', 'languages')}
    # 直接使用父配置，严格核对 dtype/shape/key/有限值，绝不 strict=False 或 ema or model。
    with torch.random.fork_rng(devices=[]):
        model = VarianceSinger(config, *(len(tables[name]) for name in ('vocabulary', 'speakers', 'languages')))
    _validate_weights(payload['ema'], model.state_dict(), '状态锚父 EMA')
    model.load_state_dict(payload['ema'], strict=True)
    model.requires_grad_(False).to(target_device).eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    del payload
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f'.{output.name}.{uuid.uuid4().hex}.partial.data')
    lock = output.with_name(f'.{output.name}.lock')
    # 独占发布锁只约束本工具，不删除或接管其他进程留下的锁。
    with lock.open('x', encoding='utf-8') as guard:
        guard.write(f'{os.getpid()}\n')
    writer = None
    try:
        writer = IndexedFeatureWriter(temporary)
        index, count, total_frames = {}, 0, 0
        for split in ('train', 'valid'):
            with closing(SplitDataset(binding['manifest_paths'][split], config)) as dataset:
                if dataset.records != records[split] or dataset.tables != tables:
                    raise ValueError('状态锚开始预测前原 Dataset 记录或映射表变化')
                sampler = FrameBatchSampler(dataset.frame_lengths, config.training.max_batch_frames,
                    config.training.max_batch_size, config.training.seed, shuffle=False)
                loader_options = {'num_workers': workers, 'batch_sampler': sampler,
                    'collate_fn': CollateTransport(collate_split_batch), 'worker_init_fn': _seed_worker,
                    'generator': torch.Generator(device='cpu').manual_seed(config.training.seed),
                    'pin_memory': device == 'cuda'}
                if workers:
                    loader_options['multiprocessing_context'] = 'spawn'
                    loader_options['persistent_workers'] = False
                    loader_options['prefetch_factor'] = 2
                loader = DataLoader(dataset, **loader_options)
                for host in loader:
                    batch = transfer_batch(host, target_device)
                    # 即使调用者套有 autocast，也保持与父 EMA eval 相同的 FP32 预测。
                    with torch.inference_mode(), torch.autocast(target_device.type, enabled=False):
                        predicted = model(batch, compute_flow=False, step=binding['parent']['step'])['state']
                    predicted = predicted.detach().cpu().numpy()
                    for i, row in enumerate(host['manifest_record']):
                        uid, frames = row['uid'], row['num_frames']
                        entry = binding['records'].get(uid)
                        if (uid in index or entry is None or entry['split'] != split
                                or entry['record_sha256'] != stable_hash(row)
                                or int(host['frame_lengths'][i]) != frames):
                            raise ValueError('状态锚批次 UID/身份/划分/精确帧数不符')
                        arrays = {'state': predicted[i, :frames].copy(),
                            'frame_mask': host['frame_mask'][i, :frames].numpy().copy(),
                            'num_frames': np.asarray(frames, dtype=np.int64),
                            'record_sha256': np.frombuffer(bytes.fromhex(entry['record_sha256']), dtype=np.uint8).copy()}
                        _validate_arrays(arrays, frames, entry['record_sha256'],
                                         registration_control_revision=config.model.registration_control_revision)
                        info = writer.add(_key(uid), arrays, uid=uid)
                        index[uid] = {'sha256': info['sha256'], 'bytes': info['bytes']}
                        count += 1
                        total_frames += frames
                        if progress is not None:
                            progress(split, uid, count)
                del loader
        if set(index) != set(binding['records']):
            raise ValueError('状态锚全 train+valid 覆盖不足，拒绝发布')
        metadata = {'schema': ANCHOR_SCHEMA, 'status': 'ready', 'parent_sha256': binding['parent_sha256'],
            'binding': binding, 'binding_sha256': stable_hash(binding), 'count': count, 'frames': total_frames,
            'index': index, 'index_sha256': stable_hash(index),
            'producer': {'python': platform.python_version(), 'torch': str(torch.__version__),
                         'device': device, 'workers': workers, 'parameters': parameter_count,
                         'precision': 'float32', 'eval': True, 'variance_vibrato_revision': 0}}
        writer.set_text_attribute(_METADATA, _json(metadata))
        writer.finalize()
        writer = None
        # 封口后正式 reader 对每一个 UID 全回读，校验数值 SHA、状态、mask 和长度。
        with VarianceStateAnchorReader(_relative(temporary), expected_binding=binding) as reader:
            for uid, entry in binding['records'].items():
                reader.get(uid, entry['frames'])
        with temporary.open('r+b') as handle:
            handle.flush()
            os.fsync(handle.fileno())
        digest = file_sha256(temporary)
        _unchanged(watched)
        _reject_aliases(output, protected)
        current_output = _identity(output) if output.exists() else None
        if current_output != before_output:
            raise ValueError('状态锚生成期间目标已被其他写入者更改，拒绝覆盖')
        if replace:
            os.replace(temporary, output)
        elif os.name == 'nt':
            # Windows rename 在目标存在时失败，避免抢占其他写入者的发布结果。
            os.rename(temporary, output)
        else:
            # POSIX 原子创建且不覆盖；链接后仅删除我们自己的临时文件名。
            os.link(temporary, output)
            temporary.unlink()
        return {'status': 'ready', 'path': _relative(output), 'sha256': digest,
            'bytes': output.stat().st_size, 'parent_sha256': binding['parent_sha256'],
            'binding_sha256': metadata['binding_sha256'], 'data': binding['data'],
            'count': count, 'frames': total_frames,
            'splits': {split: len(rows) for split, rows in records.items()},
            'producer': metadata['producer']}
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)
        lock.unlink(missing_ok=True)
