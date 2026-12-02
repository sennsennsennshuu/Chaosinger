"""将已准备的特征无损迁入单个 HDF5 容器，不调用音频或音高提取器。

迁移逐条绑定原 NPZ 字节摘要、全部数组的类型/形状/内容摘要及原清单。
只有新容器完成、原输入未变化且真实训练检查器全库通过后才提交完成回执。
失败会恢复原 prepared；旧版的删除另在完整验收后按精确路径执行。
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import time
from typing import Any
from uuid import uuid4
from itertools import zip_longest

import numpy as np

from basics.config import Config, PROJECT_ROOT, config_from_dict, project_path
from preprocessing.parallel import ordered_bounded_map
from training.data import validate_feature_arrays
from utils.checkpoint import file_sha256
from utils.progress import Progress

_STORAGE_KEYS = frozenset(('feature', 'feature_format', 'feature_index', 'feature_sha256', 'feature_bytes'))


def _json(path: Path, value: Any):
    """回执通过同目录临时文件原子提交，进度读取不会看到半份 JSON。"""
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        handle.write('\n')
    os.replace(temporary, path)


def _relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def _stat(path):
    value = path.lstat()
    if (not stat.S_ISREG(value.st_mode)
            or getattr(value, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
        raise ValueError(f'迁移输入必须为普通文件：{path.name}')
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _record_digest(record, accumulator):
    """排除纯存储字段后比较完整标注，不能用缩略清单代替原标签。"""
    payload = json.dumps({key: value for key, value in record.items() if key not in _STORAGE_KEYS},
                         ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    accumulator.update(len(payload).to_bytes(8, 'little'))
    accumulator.update(payload)


def _publication_committed(output, evidence, run_id):
    """终态 JSON 原子提交是唯一完成点；随后中断不能把有效数据再回滚。

    仅异常路径执行整文件 SHA 复核，常规迁移仍只由训练入口顺序哈希一次。
    同名旧回执、旧正式工程或被改写的容器均不能伪装成当前已提交状态。
    """
    try:
        receipt = json.loads((evidence / 'completion.json').read_text(encoding='utf-8'))
        if (not isinstance(receipt, dict) or receipt.get('run_id') != run_id
                or receipt.get('status') != 'passed'):
            return False
        report = output / 'report.json'
        container = output / 'features.data'
        return (file_sha256(report) == receipt['report_sha256']
                and _stat(container)[2] == receipt['container']['bytes']
                and file_sha256(container) == receipt['container']['sha256'])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def migrate_prepared(config: Config, *, output_dir: str | None = None, num_workers: int = 4,
                     evidence_dir: str = 'artifacts/indexed_storage',
                     previous_inventory: str | None = None) -> dict[str, Any]:
    """实际迁移既有准备工程；不创建模型或优化器，不启动训练。

    `previous_inventory` 可绑定既有全库验收的逐 NPZ SHA；不存在时仍会对当前
    原文件逐一取 SHA 并与新容器逐数组比较，但不会冒称核过历史快照。
    """
    from preprocessing.pipeline import _existing_build_is_owned, _GENERATOR
    from utils.indexed_datasets import FORMAT, IndexedFeatureWriter, feature_digest

    if type(num_workers) is not int or not 1 <= num_workers <= 32:
        raise ValueError('num_workers 必须为 1..32 的整数')
    output = project_path(output_dir or config.training.prepared_dir, output=True)
    evidence = project_path(evidence_dir, output=True)
    if not output.is_dir() or output == PROJECT_ROOT or evidence.is_relative_to(output):
        raise ValueError('迁移需要既有 prepared，且回执不能写入训练数据目录')
    _existing_build_is_owned(output)
    evidence.mkdir(parents=True, exist_ok=True)
    original = json.loads((output / 'report.json').read_text(encoding='utf-8'))
    if original.get('generator') != _GENERATOR or original.get('status') != 'ready' or original.get('errors'):
        raise ValueError('仅允许迁移已成功发布且没有错误的工程')
    if original.get('feature_storage'):
        raise ValueError('当前已为集中存储；本命令不会对同一工程重复迁移')
    if original.get('audio_spec') != config.audio:
        raise ValueError('迁移音频规格与当前配置不同，禁止重采样或隐式改变时钟')
    source_files = [output / name for name in ('report.json', 'train.jsonl', 'valid.jsonl',
                                              'vocabulary.json', 'speakers.json', 'languages.json')]
    source_shas = {_relative(path): file_sha256(path) for path in source_files}
    expected = {}
    if previous_inventory is not None:
        inventory_path = project_path(previous_inventory, output=True)
        with gzip.open(inventory_path, 'rt', encoding='utf-8') as handle:
            prior = json.load(handle)
        for split in ('train', 'valid'):
            binding = prior['splits'][split]
            if binding['manifest_sha256'] != source_shas[_relative(output / f'{split}.jsonl')]:
                raise ValueError('历史全库验收的 manifest 已变化，不能冒用其 NPZ 摘要')
            for item in binding['features']:
                expected[item['uid']] = item
    tables = {name: json.loads((output / f'{name}.json').read_text(encoding='utf-8'))
              for name in ('vocabulary', 'speakers', 'languages')}
    feature_root = output / 'features'
    root_info = feature_root.lstat()
    if (not stat.S_ISDIR(root_info.st_mode)
            or getattr(root_info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
        raise ValueError('原 features 必须为普通目录')
    identity = (root_info.st_dev, root_info.st_ino)
    run_id = uuid4().hex
    stage = output.parent / f'.{output.name}.indexed-{run_id}'
    backup = output.parent / f'.{output.name}.npz-previous-{run_id}'
    failed = output.parent / f'.{output.name}.indexed-failed-{run_id}'
    lock = output.parent / f'.{output.name}.prepare.lock'
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(run_id)
    started = time.perf_counter()
    writer = None
    result = {'status': 'migrating', 'run_id': run_id, 'pid': os.getpid(),
              'started_at': datetime.now(timezone.utc).isoformat(), 'source_sha256': source_shas,
              'features_recomputed': False, 'formal_training_started': False,
              'output': _relative(output), 'previous_build': _relative(backup),
              'format': FORMAT, 'compression': None, 'num_workers': num_workers,
              'historical_feature_sha_bound': previous_inventory is not None,
              'counts': {}, 'arrays_bytes': 0}
    progress_path = evidence / 'migration_progress.json'
    _json(progress_path, result)
    try:
        stage.mkdir()
        for name in tables:
            shutil.copyfile(output / f'{name}.json', stage / f'{name}.json')
        # 保留原始验收文本供审计；不把旧的数万 NPZ 再归档成另一份大模型产物。
        for name in ('report.json', 'train.jsonl', 'valid.jsonl'):
            archive = evidence / f'original_{name}.gz'
            with (output / name).open('rb') as reader, gzip.open(archive, 'wb', compresslevel=1) as destination:
                shutil.copyfileobj(reader, destination, 1024 * 1024)
        writer = IndexedFeatureWriter(stage / 'features.data')
        seen = set()
        frame_sum = 0
        total = sum(original['manifest_counts'].values())
        with Progress(total, 'NPZ → 单个 .data 无损迁移', unit='句') as progress, \
                gzip.open(evidence / 'record_parity.jsonl.gz', 'wt', encoding='utf-8') as parity:
            for split in ('train', 'valid'):
                before_labels, after_labels = hashlib.sha256(), hashlib.sha256()

                def load(row):
                    key = hashlib.sha256(row['uid'].encode('utf-8')).hexdigest()
                    path = feature_root / f'{key}.npz'
                    if row['feature'] != _relative(path) or row.get('split') != split:
                        raise ValueError('原清单路径或划分与本准备器协议不同')
                    before = _stat(path)
                    with path.open('rb') as source:
                        checksum = hashlib.file_digest(source, 'sha256').hexdigest()
                        source.seek(0)
                        with np.load(source, allow_pickle=False) as archive:
                            if len(archive.files) != len(set(archive.files)):
                                raise ValueError('原 NPZ 存在重复数组字段')
                            arrays = {name: archive[name] for name in archive.files}
                    if before != _stat(path):
                        raise ValueError('迁移读取期间原特征被更改')
                    if expected:
                        binding = expected[row['uid']]
                        if binding['sha256'] != checksum or binding['feature'] != row['feature']:
                            raise ValueError('原 NPZ 与既有完整验收摘要不同')
                    validate_feature_arrays(arrays, expected_frames=row['num_frames'],
                                            expected_mels=config.audio['num_mels'])
                    # 固定身份和音素编号必须原样对应，不允许迁移时重新分配 embedding 行。
                    if (int(arrays['speaker_id']) != tables['speakers'][row['singer']]
                            or int(arrays['language_id']) != tables['languages'][row['language']]):
                        raise ValueError('原数组身份与固定表不同')
                    tokens = np.asarray([tables['vocabulary'][f'{row["language"]}:{phone}']
                                         for phone in row['phones']], dtype=np.int64)
                    if not np.array_equal(tokens, arrays['tokens']):
                        raise ValueError('原音素 token 与固定词表不符')
                    return row, arrays, key, checksum, before[2]

                def rows(handle):
                    for line in handle:
                        if line.strip():
                            yield json.loads(line)

                count = 0
                with (output / f'{split}.jsonl').open(encoding='utf-8') as source_manifest, \
                        (stage / f'{split}.jsonl').open('w', encoding='utf-8', newline='\n') as destination, \
                        closing(ordered_bounded_map(load, rows(source_manifest), num_workers)) as prepared:
                    for row, arrays, key, source_sha, source_bytes in prepared:
                        if row['uid'] in seen:
                            raise ValueError('原 train/valid 存在重复 UID')
                        seen.add(row['uid'])
                        stored = writer.add(key, arrays, uid=row['uid'])
                        if stored['sha256'] != feature_digest(arrays):
                            raise ValueError('新容器读回摘要与原数组不符')
                        _record_digest(row, before_labels)
                        migrated = {**row, 'feature': _relative(output / 'features.data'),
                                    'feature_format': FORMAT, 'feature_index': stored['index'],
                                    'feature_sha256': stored['sha256'], 'feature_bytes': stored['bytes']}
                        _record_digest(migrated, after_labels)
                        destination.write(json.dumps(migrated, ensure_ascii=False, separators=(',', ':'),
                                                     allow_nan=False) + '\n')
                        parity.write(json.dumps({'uid': row['uid'], 'split': split,
                            'source_npz_sha256': source_sha, 'source_npz_bytes': source_bytes,
                            'array_sha256': stored['sha256'], 'array_bytes': stored['bytes'],
                            'fields': sorted(arrays), 'frames': row['num_frames'], 'exact': True},
                            ensure_ascii=False, separators=(',', ':')) + '\n')
                        count += 1
                        frame_sum += row['num_frames']
                        result['arrays_bytes'] += stored['bytes']
                        progress.advance(划分=split, 来源=row['dataset'], 帧数=row['num_frames'])
                        if progress.n % 100 == 0:
                            result['migrated'] = progress.n
                            result['elapsed_seconds'] = time.perf_counter() - started
                            _json(progress_path, result)
                if count != original['manifest_counts'][split] or before_labels.digest() != after_labels.digest():
                    raise ValueError('迁移前后完整标注、顺序或划分计数不同')
                result['counts'][split] = count
        if expected and len(expected) != len(seen):
            raise ValueError('历史验收清单与本次完整条目集合不一致')
        writer.finalize()
        writer = None
        for path in source_files:
            if file_sha256(path) != source_shas[_relative(path)]:
                raise ValueError('迁移期间原清单、报告或身份表被修改，禁止发布')
        current = feature_root.lstat()
        if (current.st_dev, current.st_ino) != identity:
            raise ValueError('迁移期间原特征目录身份被替换')
        revised = dict(original)
        revised['feature_storage'] = {'format': FORMAT, 'path': _relative(output / 'features.data'),
                                     'compression': None, 'arrays_precision': 'unchanged'}
        revised['storage_migration'] = {'run_id': run_id, 'features_recomputed': False,
            'all_array_values_exact': True, 'all_labels_order_splits_unchanged': True,
            'source_report_sha256': source_shas[_relative(output / 'report.json')],
            'migrated_at': datetime.now(timezone.utc).isoformat()}
        _json(stage / 'report.json', revised)
        output.rename(backup)
        stage.rename(output)
        result['recordings'] = len(original['recordings'])
        return _verify_published(config, output, result, evidence,
                                 initial_elapsed=time.perf_counter() - started)
    except BaseException as exc:
        if _publication_committed(output, evidence, run_id):
            exc.add_note('新数据与终态回执已完整提交；保留已验收的新工程，不回滚为旧版。')
            raise
        if writer is not None:
            writer.close()
        # 以磁盘真实目录状态回滚，不依赖 rename 后才赋值的 Python 标志。
        # 中断可以落在“改名已成功、swapped=True 尚未执行”的任意一条指令间。
        restored = False
        if backup.exists():
            if output.exists() and not stage.exists():
                output.rename(failed)
            if not output.exists():
                backup.rename(output)
                restored = True
        result.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error_type=type(exc).__name__, message=str(exc), previous_build_restored=restored,
                      elapsed_seconds=time.perf_counter() - started)
        _json(evidence / f'failure_{run_id}.json', result)
        _json(progress_path, result)
        raise
    finally:
        if lock.exists() and lock.read_text(encoding='utf-8') == run_id:
            lock.unlink()


def _verify_published(config, output, result, evidence, *, initial_elapsed=0.0):
    """单独完成全库验收；既可接普通迁移，也可接保留候选的发布续接。"""
    from training.runner import inspect_prepared_data
    started = time.perf_counter()
    progress_path = evidence / 'migration_progress.json'
    total = sum(result['counts'].values())
    result['status'] = 'verifying_training_entry'
    _json(progress_path, result)
    verification = config_from_dict(config.to_dict())
    verification.training.prepared_dir = _relative(output)
    with Progress(total, '集中 .data 训练入口全库验收', unit='句') as progress:
        def checked(record, frames):
            progress.advance(来源=record['dataset'], 帧数=frames)
            if progress.n % 100 == 0:
                result['verified'] = progress.n
                _json(progress_path, result)
        inventory = inspect_prepared_data(verification, progress=checked)
    if {name: len(rows) for name, rows in inventory.records.items()} != result['counts']:
        raise ValueError('实际训练入口读取数量与迁移前划分不同')
    inventory_path = evidence / 'feature_inventory.json.gz'
    with gzip.open(inventory_path, 'wt', encoding='utf-8') as handle:
        json.dump(inventory.metadata['data'], handle, ensure_ascii=False,
                  separators=(',', ':'), allow_nan=False)
    container = inventory.metadata['data']['containers'][_relative(output / 'features.data')]
    result.update(status='passed', completed_at=datetime.now(timezone.utc).isoformat(),
                  phrases=sum(result['counts'].values()),
                  frames=sum(sum(lengths) for lengths in inventory.lengths.values()),
                  container=container, data_fingerprint=inventory.metadata['data']['fingerprint'],
                  all_array_values_exact=True, all_labels_order_splits_unchanged=True,
                  inventory=_relative(inventory_path), inventory_sha256=file_sha256(inventory_path),
                  report_sha256=file_sha256(output / 'report.json'),
                  previous_build_deleted=False, elapsed_seconds=initial_elapsed + time.perf_counter() - started)
    # 最后提交唯一终态；进度写入失败时，不能留下 passed 回执再回滚数据。
    _json(progress_path, result)
    _json(evidence / 'completion.json', result)
    return result


def resume_prepared_publication(config: Config, *, output_dir: str | None = None,
                                evidence_dir: str = 'artifacts/indexed_storage'):
    """复用已封口候选，恢复因 Windows 目录占用失败的发布，不重做数组迁移。

    原失败回执保持不变；恢复前重验原清单/表 SHA、候选完整标注、全部条目
    与原迁移的逐数组等价收据，发布后仍执行同一真实训练入口的全量检查。
    """
    from preprocessing.pipeline import _existing_build_is_owned
    from utils.indexed_datasets import FORMAT, IndexedFeatureReader

    output = project_path(output_dir or config.training.prepared_dir, output=True)
    evidence = project_path(evidence_dir, output=True)
    progress_path = evidence / 'migration_progress.json'
    prior = json.loads(progress_path.read_text(encoding='utf-8'))
    run_id = prior['run_id']
    if (not isinstance(run_id, str) or len(run_id) != 32
            or any(c not in '0123456789abcdef' for c in run_id)
            or prior.get('status') not in ('failed', 'interrupted') or prior.get('output') != _relative(output)):
        raise ValueError('不存在匹配当前工程的失败迁移，拒绝猜测候选目录')
    stage = output.parent / f'.{output.name}.indexed-{run_id}'
    backup = output.parent / f'.{output.name}.npz-previous-{run_id}'
    failed = output.parent / f'.{output.name}.indexed-resume-failed-{uuid4().hex}'
    if not stage.is_dir() or stage.is_symlink() or backup.exists():
        raise ValueError('恢复只接受原正式工程与封口候选均在、未换位的明确状态')
    expected_files = {'report.json', 'train.jsonl', 'valid.jsonl', 'vocabulary.json',
                      'speakers.json', 'languages.json'}
    if set(prior['source_sha256']) != {_relative(output / name) for name in expected_files}:
        raise ValueError('原迁移来源文件集合不完整')
    lock = output.parent / f'.{output.name}.prepare.lock'
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(run_id)
    result = dict(prior)
    for key in ('error_type', 'message', 'previous_build_restored'):
        result.pop(key, None)
    result['resumed_publication'] = {'prior_failure': _relative(evidence / f'failure_{run_id}.json'),
                                     'resumed_at': datetime.now(timezone.utc).isoformat()}
    started = time.perf_counter()
    try:
        _existing_build_is_owned(output)
        for name in expected_files:
            if file_sha256(output / name) != prior['source_sha256'][_relative(output / name)]:
                raise ValueError('原清单、报告或身份表已变，不能续用历史候选')
        report = json.loads((stage / 'report.json').read_text(encoding='utf-8'))
        if (report['storage_migration']['run_id'] != run_id or report['status'] != 'ready'
                or report['feature_storage']['format'] != FORMAT
                or report['manifest_counts'] != prior['counts'] or report['audio_spec'] != config.audio
                or report['storage_migration']['source_report_sha256']
                != prior['source_sha256'][_relative(output / 'report.json')]):
            raise ValueError('封口候选来源或配置与失败迁移不符')
        for name in ('vocabulary.json', 'speakers.json', 'languages.json'):
            if file_sha256(stage / name) != prior['source_sha256'][_relative(output / name)]:
                raise ValueError('候选身份/词表不是原字节')
        with IndexedFeatureReader(stage / 'features.data') as reader:
            if len(reader) != sum(prior['counts'].values()):
                raise ValueError('候选未完整封口或实际条目数量不同')
        source_digest, target_digest = hashlib.sha256(), hashlib.sha256()
        with gzip.open(evidence / 'record_parity.jsonl.gz', 'rt', encoding='utf-8') as parity:
            total, array_bytes = 0, 0
            for split in ('train', 'valid'):
                count = 0
                with (output / f'{split}.jsonl').open(encoding='utf-8') as old, \
                        (stage / f'{split}.jsonl').open(encoding='utf-8') as new:
                    for old_line, new_line in zip_longest(old, new):
                        if old_line is None or new_line is None:
                            raise ValueError('原/候选清单条数不同')
                        original, migrated = json.loads(old_line), json.loads(new_line)
                        _record_digest(original, source_digest)
                        _record_digest(migrated, target_digest)
                        proof = json.loads(next(parity))
                        if (migrated['uid'] != proof['uid'] or migrated['split'] != proof['split']
                                or proof['exact'] is not True
                                or migrated['feature_sha256'] != proof['array_sha256']
                                or migrated['feature_bytes'] != proof['array_bytes']
                                or migrated['num_frames'] != proof['frames']
                                or migrated['feature_format'] != FORMAT
                                or migrated['feature'] != _relative(output / 'features.data')
                                or migrated['feature_index']
                                != hashlib.sha256(migrated['uid'].encode('utf-8')).hexdigest()):
                            raise ValueError('候选条目与原逐数组等价证据不符')
                        count += 1
                        total += 1
                        array_bytes += proof['array_bytes']
                if count != prior['counts'][split]:
                    raise ValueError('划分数量不同')
            if next(parity, None) is not None or source_digest.digest() != target_digest.digest():
                raise ValueError('原完整标注、顺序或证据范围不同')
            if array_bytes != prior['arrays_bytes']:
                raise ValueError('全部原数组字节数不同')
        result.update(migrated=total, recordings=len(report['recordings']),
                      resumed_candidate_labels_and_receipts_verified=True)
        output.rename(backup)
        stage.rename(output)
        return _verify_published(config, output, result, evidence,
                                 initial_elapsed=prior['elapsed_seconds'] + time.perf_counter() - started)
    except BaseException as exc:
        if _publication_committed(output, evidence, run_id):
            exc.add_note('新数据与终态回执已完整提交；保留已验收的新工程，不回滚为旧版。')
            raise
        restored = False
        if backup.exists():
            if output.exists() and not stage.exists():
                output.rename(failed)
            if not output.exists():
                backup.rename(output)
                restored = True
        result.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error_type=type(exc).__name__, message=str(exc), previous_build_restored=restored)
        _json(evidence / f'resume_failure_{uuid4().hex}.json', result)
        _json(progress_path, result)
        raise
    finally:
        if lock.exists() and lock.read_text(encoding='utf-8') == run_id:
            lock.unlink()
