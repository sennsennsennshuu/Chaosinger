"""读取集中 HDF5 .data 和固定词表；旧 NPZ 仅供显式迁移与历史兼容。"""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from multiprocessing.util import Finalize
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from basics.config import PROJECT_ROOT, project_path
from basics.controls import feature_registry_hash as registry_hash
from basics.masking import acoustic_supervision_mask

# 每个未加 batch 的 NPZ 必须自带 mask。未知乐谱尾部与 batch padding 都不能参与训练。
TOKEN_FIELDS = {'tokens': np.dtype('int64'), 'token_durations': np.dtype('int64'),
                'token_mask': np.dtype('bool')}
FRAME_FIELDS = {
    'mel': np.dtype('float32'), 'f0': np.dtype('float32'), 'voiced': np.dtype('bool'),
    'mel2ph': np.dtype('int64'), 'frame_mask': np.dtype('bool'),
    'audio_frame_mask': np.dtype('bool'), 'phone_mask': np.dtype('bool'), 'note_mask': np.dtype('bool'),
    'note_midi': np.dtype('float32'), 'note_rest': np.dtype('bool'),
    'note_phase': np.dtype('float32'), 'phone_phase': np.dtype('float32'),
    'note_duration': np.dtype('float32'),
}
IDENTITY_FIELDS = ('speaker_id', 'language_id')
FEATURE_FIELDS = frozenset((*TOKEN_FIELDS, *FRAME_FIELDS, *IDENTITY_FIELDS))


def table_fingerprint(tables: Mapping[str, dict[str, int]]) -> str:
    """哈希放在 manifest/report，不往约定的扁平 JSON 映射中插入额外字段。"""
    payload = json.dumps(dict(tables), ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'JSON 存在重复键：{key!r}')
        result[key] = value
    return result


def _prepared_path(value: str | Path) -> Path:
    """配置和记录使用相对路径；兼容调用方已解析的项目内 Path，不允许外部 prepared。"""
    path = Path(value)
    if path.is_absolute():
        if not isinstance(value, Path):
            raise ValueError('公开路径字符串必须相对项目根')
        resolved = path.resolve()
        if not resolved.is_relative_to(PROJECT_ROOT):
            raise ValueError('prepared 数据必须位于项目目录内')
        return resolved
    if path.drive or path.root:
        raise ValueError('prepared 路径不能指定盘符或根目录')
    return project_path(path, output=True)


def _read_table(path: Path, name: str) -> dict[str, int]:
    with path.open('r', encoding='utf-8-sig') as handle:
        table = json.load(handle, object_pairs_hook=_unique_object)
    if (not isinstance(table, dict) or not table
            or any(not isinstance(key, str) or not key or type(value) is not int
                   for key, value in table.items())
            or sorted(table.values()) != list(range(len(table)))):
        raise ValueError(f'{name} 必须是从 0 连续编号的 {{name:id}} 映射')
    if name == 'vocabulary' and (table.get('<pad>') != 0 or len(table) < 2
                               or any(':' not in key for key in table if key != '<pad>')):
        raise ValueError("vocabulary 必须含 '<pad>':0，其余键必须是 language:phone")
    return table


class FeatureStore:
    """一次解析容器路径、每个进程独立打开只读句柄，避免逐样本目录遍历。

    新清单必须显式绑定容器格式、条目索引、UID、完整数组摘要和字节数。
    旧 NPZ 读取只用于迁移或旧测试，不会由新版准备器继续生成。
    """

    def __init__(self):
        self._paths = {}
        self._readers = {}

    def path(self, record: Mapping[str, Any]) -> Path:
        value = record['feature']
        if value not in self._paths:
            self._paths[value] = _prepared_path(value)
        return self._paths[value]

    def is_indexed(self, record: Mapping[str, Any]) -> bool:
        path = self.path(record)
        if path.suffix.lower() == '.data':
            from utils.indexed_datasets import FORMAT
            if record.get('feature_format') != FORMAT:
                raise ValueError('集中 .data 必须声明正确的 feature_format')
            index, digest = record.get('feature_index'), record.get('feature_sha256')
            if (not isinstance(index, str) or len(index) != 64
                    or any(c not in '0123456789abcdef' for c in index)
                    or not isinstance(digest, str) or len(digest) != 64
                    or any(c not in '0123456789abcdef' for c in digest)
                    or type(record.get('feature_bytes')) is not int or record['feature_bytes'] <= 0):
                raise ValueError('集中 .data 缺少合法索引、数组 SHA256 或正字节数')
            if index != hashlib.sha256(record['uid'].encode('utf-8')).hexdigest():
                raise ValueError('集中 .data 的索引与原 UID 不一致')
            return True
        if path.suffix.lower() != '.npz' or any(
                name in record for name in ('feature_index', 'feature_format', 'feature_sha256', 'feature_bytes')):
            raise ValueError('不支持的特征格式或混用的新旧存储字段')
        return False

    def _reader(self, record):
        path = self.path(record)
        if path not in self._readers:
            from utils.indexed_datasets import IndexedFeatureReader
            self._readers[path] = IndexedFeatureReader(path)
        return self._readers[path]

    def read(self, record: Mapping[str, Any]) -> dict[str, np.ndarray]:
        if self.is_indexed(record):
            arrays = self._reader(record).read(record['feature_index'], uid=record['uid'],
                                               checksum=record['feature_sha256'])
            if sum(value.nbytes for value in arrays.values()) != record['feature_bytes']:
                raise ValueError('集中条目实际数组字节数与清单不符')
            return arrays
        with np.load(self.path(record), allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError('旧 NPZ 中存在重复数组名')
            return {name: archive[name] for name in archive.files}

    def close(self):
        for reader in self._readers.values():
            reader.close()
        self._readers.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __getstate__(self):
        # Windows spawn 不得继承 HDF5 原生句柄；子进程按各自 PID 延迟重开。
        return {'_paths': self._paths, '_readers': {}}

    def __del__(self):
        self.close()


@contextmanager
def open_feature_arrays(record, *, store=None):
    """供数据检查器复用同一读取协议；离开一次性调用后及时释放文件句柄。"""
    if store is not None:
        yield store.read(record)
    else:
        with FeatureStore() as temporary:
            yield temporary.read(record)


def validate_feature_arrays(values: Mapping[str, np.ndarray], *, expected_frames: int | None = None,
                            expected_mels: int = 128) -> tuple[int, int]:
    """准备阶段与读取阶段复用严格校验，防止错误 padding、假帧与 object 数组进入训练。"""
    missing, extra = FEATURE_FIELDS - values.keys(), values.keys() - FEATURE_FIELDS
    if missing or extra:
        raise ValueError(f'特征字段不符，缺少={sorted(missing)}，多余={sorted(extra)}；旧数据请先迁移')
    for name, value in values.items():
        if not isinstance(value, np.ndarray) or value.dtype.hasobject:
            raise ValueError(f'特征 {name} 必须是无需 pickle 的 ndarray')
    mel = values['mel']
    if mel.ndim != 2 or mel.shape[0] < 1 or mel.shape[1] != expected_mels:
        raise ValueError(f'mel 必须为非空 [T,{expected_mels}]')
    frames = int(mel.shape[0])
    if expected_frames is not None and (type(expected_frames) is not int or expected_frames != frames):
        raise ValueError('manifest 的 num_frames 与特征不一致')
    tokens = values['tokens']
    if tokens.ndim != 1 or len(tokens) == 0:
        raise ValueError('tokens 必须是非空 [N]')
    token_count = len(tokens)
    for name, dtype in TOKEN_FIELDS.items():
        value = values[name]
        if value.shape != (token_count,) or value.dtype != dtype:
            raise ValueError(f'{name} 必须是 {dtype} [N]')
    if (tokens <= 0).any() or not values['token_mask'].all() or (values['token_durations'] < 0).any():
        raise ValueError('未 padding 的音素必须有效；零帧 token 可以保留，时长不能为负')
    for name, dtype in FRAME_FIELDS.items():
        value = values[name]
        tail = (expected_mels,) if name == 'mel' else ()
        if value.shape != (frames, *tail) or value.dtype != dtype:
            raise ValueError(f'{name} 必须是 {dtype}，形状 {(frames, *tail)}')
        if value.dtype.kind == 'f' and not np.isfinite(value).all():
            raise ValueError(f'{name} 含 NaN 或 Inf')
    for name in IDENTITY_FIELDS:
        if values[name].shape != () or values[name].dtype != np.dtype('int64') or int(values[name]) < 0:
            raise ValueError(f'{name} 必须是非负 int64 标量')
    mask = values['frame_mask']
    expected_mask = values['audio_frame_mask'] & values['phone_mask'] & values['note_mask']
    if not np.array_equal(mask, expected_mask) or not mask.any():
        raise ValueError('frame_mask 必须为音频/音素/乐谱有效区域的交集，且至少有一帧')
    if not acoustic_supervision_mask(values).any():
        raise ValueError('没有可用于真实频谱重建的已知覆盖帧')
    index = values['mel2ph']
    if (index < 0).any() or (index > token_count).any() or (index[mask] < 1).any():
        raise ValueError('mel2ph 必须在 [0,N]；每个 frame_mask=true 位置必须 >=1')
    if not np.array_equal(index > 0, values['phone_mask']):
        raise ValueError('phone_mask 必须与 mel2ph 的真实音素覆盖一致')
    counts = np.bincount(index, minlength=token_count + 1)[1:]
    if not np.array_equal(counts, values['token_durations']):
        raise ValueError('token_durations 必须来自真实帧分配，不能给零事件补假帧')
    if (values['f0'] < 0).any() or not np.array_equal(values['voiced'], values['f0'] > 0):
        raise ValueError('f0 必须为非负 Hz；voiced 必须等于观测 f0>0，不由 rest 推断')
    for name in ('note_phase', 'phone_phase'):
        if ((values[name] < 0) | (values[name] > 1)).any():
            raise ValueError(f'{name} 必须在 [0,1]')
    if (values['note_duration'] < 0).any() or (values['note_duration'][values['note_mask']] <= 0).any():
        raise ValueError('已知音符帧必须拥有真实的正秒数时长')
    return frames, token_count


class PreparedDataset(Dataset):
    """延迟读取指定 manifest 的集中条目；词表和身份沿用固定 ID。"""

    def __init__(self, manifest_path: str | Path):
        self.manifest_path = _prepared_path(manifest_path)
        self.records: list[dict[str, Any]] = []
        self._feature_store = FeatureStore()
        self._worker_cleanup_pid = None
        seen: set[str] = set()
        with self.manifest_path.open('r', encoding='utf-8-sig') as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line, object_pairs_hook=_unique_object)
                if not isinstance(record, dict) or record.get('schema_version') != 1:
                    raise ValueError(f'manifest 行 {line_number} 的 schema_version 无效')
                for key in ('uid', 'dataset', 'singer', 'language', 'audio', 'group', 'feature'):
                    if not isinstance(record.get(key), str) or not record[key]:
                        raise ValueError(f'manifest 行 {line_number} 缺少非空 {key}')
                if type(record.get('num_frames')) is not int or record['num_frames'] < 1:
                    raise ValueError(f'{record["uid"]} 缺少正整数 num_frames，无法规划动态 batch')
                if record['uid'] in seen:
                    raise ValueError(f'manifest 重复 uid：{record["uid"]}')
                seen.add(record['uid'])
                self._feature_store.is_indexed(record)
                self.records.append(record)
        if not self.records:
            raise ValueError('manifest 不能为空；不能在加载器中偷偷构造验证集')
        default_tables = {name: (self.manifest_path.parent / f'{name}.json').relative_to(PROJECT_ROOT).as_posix()
                          for name in ('vocabulary', 'speakers', 'languages')}
        table_paths = self.records[0].get('tables', default_tables)
        if not isinstance(table_paths, dict) or set(table_paths) != set(default_tables):
            raise ValueError('manifest.tables 必须完整声明 vocabulary/speakers/languages')
        self.tables = {name: _read_table(_prepared_path(value), name) for name, value in table_paths.items()}
        self.vocabulary = self.tables['vocabulary']
        self.speakers = self.tables['speakers']
        self.languages = self.tables['languages']
        self.table_fingerprint = table_fingerprint(self.tables)
        # 本次 Dataset 构造的程序契约固定；每条仍严格比较自己的原始指纹。
        expected_registry_hash = registry_hash()
        for record in self.records:
            if record.get('tables', default_tables) != table_paths:
                raise ValueError('同一 manifest 不能混用不同准备工程的映射表')
            if record.get('table_fingerprint') != self.table_fingerprint:
                raise ValueError(f'{record["uid"]} 的固定映射表哈希不匹配')
            if record.get('registry_hash') != expected_registry_hash:
                raise ValueError(f'{record["uid"]} 的控制 registry 与当前程序不兼容')
            if record['singer'] not in self.speakers or record['language'] not in self.languages:
                raise ValueError(f'{record["uid"]} 身份不在准备工程映射表中')
        # 暴露 manifest 帧数给动态预算；不为获取长度提前打开全量特征。
        self.frame_lengths = [record['num_frames'] for record in self.records]
        self.lengths = self.frame_lengths

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if torch.utils.data.get_worker_info() is not None:
            pid = os.getpid()
            if self._worker_cleanup_pid != pid:
                # 提前关闭本进程的原生读取器，避免 HDF5／SQLite 留到解释器退出时析构。
                # SplitDataset.close 同时管理分析库和内嵌缓存。
                Finalize(None, self.close, exitpriority=10)
                self._worker_cleanup_pid = pid
        record = self.records[index]
        try:
            arrays = self._feature_store.read(record)
            expected_mels = record.get('audio_spec', {}).get('num_mels', 128)
            frames, _ = validate_feature_arrays(arrays, expected_frames=record['num_frames'], expected_mels=expected_mels)
            if int(arrays['speaker_id']) != self.speakers[record['singer']]:
                raise ValueError('speaker_id 与固定身份表不符')
            if int(arrays['language_id']) != self.languages[record['language']]:
                raise ValueError('language_id 与固定语言表不符')
            expected_tokens = np.asarray([self.vocabulary[f'{record["language"]}:{phone}']
                                          for phone in record['phones']], dtype=np.int64)
            if not np.array_equal(expected_tokens, arrays['tokens']):
                raise ValueError('tokens 与 language:phone 固定词表不符')
            item = {name: torch.from_numpy(np.array(value, copy=True, order='C'))
                    for name, value in arrays.items()}
            item.update({key: record[key] for key in ('uid', 'dataset', 'singer', 'language', 'audio', 'group', 'feature')})
            item['metadata'] = record.get('metadata', {})
            item['num_frames'] = frames
            item['manifest_record'] = record
            return item
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ValueError(f'读取 {record["uid"]} / {record["feature"]} 失败：{exc}') from exc

    def close(self):
        self._feature_store.close()

    def __del__(self):
        if hasattr(self, '_feature_store'):
            self.close()


def collate_batch(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """按 [B,T,...]/[B,N] padding；帧数包含未知尾部，损失必须另用 frame_mask。"""
    if not items:
        raise ValueError('collate_batch 不接受空列表')
    frame_lengths = torch.tensor([int(item['mel'].shape[0]) for item in items], dtype=torch.long)
    token_lengths = torch.tensor([int(item['tokens'].shape[0]) for item in items], dtype=torch.long)
    if (frame_lengths < 1).any() or (token_lengths < 1).any():
        raise ValueError('不接受空帧或空 token 样本')
    batch_size, max_frames, max_tokens = len(items), int(frame_lengths.max()), int(token_lengths.max())
    batch: dict[str, Any] = {}
    for name in (*TOKEN_FIELDS, *FRAME_FIELDS):
        first = items[0][name]
        limit = max_tokens if name in TOKEN_FIELDS else max_frames
        fill = name == 'note_rest'
        output = torch.full((batch_size, limit, *first.shape[1:]), fill, dtype=first.dtype, device=first.device)
        for index, item in enumerate(items):
            value = item[name]
            length = int(token_lengths[index]) if name in TOKEN_FIELDS else int(frame_lengths[index])
            if value.shape != (length, *first.shape[1:]) or value.dtype != first.dtype or value.device != first.device:
                raise ValueError(f'batch 内 {name} 的形状、dtype 或设备不一致')
            output[index, :length] = value
        batch[name] = output
    for name in IDENTITY_FIELDS:
        batch[name] = torch.stack([item[name].reshape(()) for item in items]).long()
    for name in ('uid', 'dataset', 'singer', 'language', 'audio', 'group', 'feature', 'metadata', 'manifest_record'):
        batch[name] = [item.get(name) for item in items]
    batch['frame_lengths'] = frame_lengths
    batch['lengths'] = frame_lengths
    batch['num_frames'] = frame_lengths
    batch['token_lengths'] = token_lengths
    if (batch['mel2ph'][batch['frame_mask']] < 1).any():
        raise ValueError('有效 batch 帧必须指向真实音素，不能把 padding 当作音素')
    return batch
