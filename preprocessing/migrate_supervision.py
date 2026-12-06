"""升级已发布的训练数据，移除声乐监督，并按来源规则归并 STD 歌手。"""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from basics.config import Config, PROJECT_ROOT, config_fingerprint, project_path
from basics.controls import feature_registry_hash as registry_hash
from preprocessing.adapters import _resolve_identity, relative_project_path
from preprocessing.migrate_indexed import _json, _stat
from preprocessing.pipeline import _GENERATOR, _existing_build_is_owned, _load_sources, _publish
from training.data import FEATURE_FIELDS, _read_table, _unique_object, table_fingerprint, validate_feature_arrays
from utils.checkpoint import file_sha256
from utils.indexed_datasets import FORMAT, IndexedFeatureReader, IndexedFeatureWriter, feature_digest
from utils.progress import Progress

# 旧版本中确实存在的字段。整套数据只允许删除这些字段，遇到未知内容立即停下。
_OLD_ARRAYS = frozenset({'controls', 'control_mask', 'control_anchor_mask', 'registration',
                         'registration_mask', 'registration_anchor_mask', 'onset', 'onset_mask',
                         'onset_anchor_mask', 'ranking_pairs'})
_OLD_FIELDS = ('controls', 'source_controls', 'source_comparisons', 'comparisons', 'comparison_supervision',
               'label_coverage', 'label_semantics', 'vocal_annotations', 'vocal_annotation_overlay',
               'weak_phonation_labels_require_voiced_nonrest')
_TABLES = ('vocabulary', 'speakers', 'languages')
_SPLITS = ('train', 'valid')


def _drop_vocal_fields(value: dict) -> dict:
    # 只在已知承载标签的结构层调用；音素事件、音高、歌曲分组和原始录音名保持不变。
    return {key: field for key, field in value.items() if key not in _OLD_FIELDS}


def _identity_plan(report, tables, sources):
    """从当前数据源配置解析标准身份，先校验每条旧行及多对一映射。"""
    recordings = {}
    merged = {}
    source_keys = {key for key, entry in sources.items() if entry['source'] == 'std'}
    for record in report['recordings']:
        dataset, name, before = (record[key] for key in ('dataset', 'source_name', 'singer'))
        key = dataset, name
        if key in recordings or before not in tables['speakers']:
            raise ValueError(f'原录音报告包含重复或未登记的身份：{key}')
        after, detail = before, None
        if dataset in source_keys:
            source = sources[dataset]
            language = record['language']
            if language != source['language']:
                raise ValueError(f'STD 录音语言与来源配置冲突：{name}')
            after, detail = _resolve_identity(source['speaker'], name, 'speaker')
            if before not in (f'std:{language}:{name}', after):
                raise ValueError(f'STD 原身份与录音名不符：{name}')
            if merged.setdefault(before, after) != after:
                raise ValueError(f'一个旧歌手被归至不同的 STD 行：{before}')
        recordings[key] = (record, after, detail)
    unaffected = sorted(tables['speakers'].keys() - merged.keys(), key=tables['speakers'].__getitem__)
    new_std = sorted(set(merged.values()))
    if set(unaffected) & set(new_std):
        raise ValueError('STD 的合并身份与其他数据源冲突')
    if len(merged) > len(new_std) and source_keys == {'std_ja', 'std_zh'} and len(new_std) != 6:
        raise ValueError('STD 两个语言来源的现有全集应解析为六位歌手')
    speakers = {name: index for index, name in enumerate(unaffected + new_std)}
    return recordings, speakers


def _npz_receipts(value: str | None) -> dict:
    """可额外逐条绑定已有的原始 NPZ 回执，包括文件字节和全部数组。"""
    if value is None:
        return {}
    with gzip.open(project_path(value, output=True), 'rt', encoding='utf-8') as handle:
        receipts = {}
        for line in handle:
            item = json.loads(line, object_pairs_hook=_unique_object)
            if item['uid'] in receipts or item.get('exact') is not True:
                raise ValueError('旧 NPZ 回执存在重复 UID 或未验收记录')
            receipts[item['uid']] = item
    if not receipts:
        raise ValueError('旧 NPZ 回执表不能为空')
    return receipts


def _rewrite(config, source, output, stage, source_report, sources, tables, run_id, evidence, npz_receipts):
    recordings, speakers = _identity_plan(source_report, tables, sources)
    next_tables = {**tables, 'speakers': speakers}
    previous_fingerprint, next_fingerprint = table_fingerprint(tables), table_fingerprint(next_tables)
    registry = registry_hash()
    stored_paths = {name: relative_project_path(output / f'{name}.json') for name in _TABLES}
    source_home = Path(source_report['output_dir'])
    feature_path = output / 'features.data'
    old_container = source / 'features.data'
    is_indexed = old_container.is_file()
    if is_indexed and npz_receipts:
        raise ValueError('NPZ 回执只可用于 NPZ 源构建')
    seen_uids, recording_keys = set(), set()
    changes, removed = Counter(), Counter()
    counts = {}
    frames = 0
    original_count = source_report['manifest_counts']
    # HDF5 原件的每条摘要由 reader 校验；NPZ 归档显式固定到原 UID 命名的普通文件。
    reader_context = IndexedFeatureReader(old_container) if is_indexed else nullcontext(None)
    with reader_context as reader, IndexedFeatureWriter(stage / 'features.data') as writer, \
            Progress(sum(original_count.values()), '移除旧声乐标签并归并歌手', unit='句') as progress:
        if reader is not None and len(reader) != progress.total:
            raise ValueError('原容器索引计数与报告不一致')
        for split in _SPLITS:
            count = 0
            with (source / f'{split}.jsonl').open(encoding='utf-8-sig') as incoming, \
                    (stage / f'{split}.jsonl').open('w', encoding='utf-8', newline='\n') as outgoing:
                for line in incoming:
                    if not line.strip():
                        continue
                    row = json.loads(line, object_pairs_hook=_unique_object)
                    uid = row['uid']
                    key = hashlib.sha256(uid.encode('utf-8')).hexdigest()
                    if (uid in seen_uids or row.get('split') != split
                            or row.get('audio_spec') != config.audio
                            or row.get('table_fingerprint') != previous_fingerprint
                            or row.get('registry_hash') != source_report['registry_hash']):
                        raise ValueError(f'原清单身份、时钟或固定表与报告不一致：{uid}')
                    seen_uids.add(uid)
                    metadata = row['metadata']
                    record_key = row['dataset'], metadata['source_name']
                    record, singer, detail = recordings[record_key]
                    if any(record[field] != row[field] for field in ('audio', 'singer', 'language', 'group')):
                        raise ValueError(f'原清单身份与录音报告不一致：{uid}')
                    recording_keys.add(record_key)
                    if reader is not None:
                        if (row['feature_format'] != FORMAT or row['feature_index'] != key
                                or Path(row['feature']) != source_home / 'features.data'):
                            raise ValueError(f'原集中索引与 UID 不一致：{uid}')
                        arrays = reader.read(key, uid=uid, checksum=row['feature_sha256'])
                        if sum(value.nbytes for value in arrays.values()) != row['feature_bytes']:
                            raise ValueError(f'原特征字节计数不一致：{uid}')
                    else:
                        expected = Path('features') / f'{key}.npz'
                        if Path(row['feature']) != source_home / expected:
                            raise ValueError(f'原 NPZ 路径与 UID 不一致：{uid}')
                        path = source / expected
                        before = _stat(path)
                        with path.open('rb') as handle:
                            if npz_receipts:
                                item = npz_receipts[uid]
                                if (item['split'] != split or item['source_npz_bytes'] != before[2]
                                        or hashlib.file_digest(handle, 'sha256').hexdigest() != item['source_npz_sha256']):
                                    raise ValueError(f'原 NPZ 与历史文件摘要不符：{uid}')
                                handle.seek(0)
                            with np.load(handle, allow_pickle=False) as archive:
                                if len(archive.files) != len(set(archive.files)):
                                    raise ValueError(f'原 NPZ 包含重复数组字段：{uid}')
                                arrays = {name: archive[name] for name in archive.files}
                        if _stat(path) != before:
                            raise RuntimeError(f'读取中原特征已改变：{uid}')
                        if npz_receipts and feature_digest(arrays) != item['array_sha256']:
                            raise ValueError(f'原 NPZ 解码数组与历史摘要不符：{uid}')
                    extra = arrays.keys() - FEATURE_FIELDS
                    if extra - _OLD_ARRAYS:
                        raise ValueError(f'存在未定义的旧特征字段：{uid} {sorted(extra - _OLD_ARRAYS)}')
                    removed.update(extra)
                    retained = {name: value for name, value in arrays.items() if name in FEATURE_FIELDS}
                    validate_feature_arrays(retained, expected_frames=row['num_frames'],
                                            expected_mels=config.audio['num_mels'])
                    if (int(retained['speaker_id']) != tables['speakers'][row['singer']]
                            or int(retained['language_id']) != tables['languages'][row['language']]):
                        raise ValueError(f'原特征身份与清单不一致：{uid}')
                    frames += row['num_frames']
                    if singer != row['singer']:
                        changes[singer] += 1
                    # 除 speaker_id 外复用原数组。writer 在提交每条前从磁盘完整重读并校验精确摘要。
                    if int(retained['speaker_id']) != speakers[singer]:
                        retained['speaker_id'] = np.asarray(speakers[singer], dtype=retained['speaker_id'].dtype)
                    stored = writer.add(key, retained, uid=uid)
                    if stored['sha256'] != feature_digest(retained):
                        raise RuntimeError(f'新容器内容与保留数组不符：{uid}')
                    clean_meta = _drop_vocal_fields(metadata)
                    if detail is not None:
                        clean_meta.update(speaker_resolution=detail,
                                          dataset_configuration=sources[row['dataset']]['_configuration'])
                    new_row = _drop_vocal_fields(row)
                    new_row.update(singer=singer, metadata=clean_meta, tables=stored_paths,
                                   registry_hash=registry, table_fingerprint=next_fingerprint,
                                   feature=relative_project_path(feature_path), feature_format=FORMAT, feature_index=key,
                                   feature_sha256=stored['sha256'], feature_bytes=stored['bytes'])
                    outgoing.write(json.dumps(new_row, ensure_ascii=False, separators=(',', ':'),
                                              allow_nan=False) + '\n')
                    count += 1
                    progress.advance(划分=split)
            if count != original_count[split]:
                raise ValueError(f'原缓存 {split} 条数与报告不一致')
            counts[split] = count
    if npz_receipts and seen_uids != npz_receipts.keys():
        raise ValueError('原 NPZ 清单与历史回执覆盖不一致')
    if recording_keys != recordings.keys():
        raise ValueError('原录音报告与清单覆盖不一致')
    for name in _TABLES:
        _json(stage / f'{name}.json', next_tables[name])
    report = _drop_vocal_fields(source_report)
    # 老准备缓存和目录沿革只适用于原构建，不绑定到新的表和容器。
    for name in ('recovery_cache', 'storage_migration', 'directory_relocation', 'config_fingerprint', 'execution'):
        report.pop(name, None)
    report.update(run_id=run_id, output_dir=relative_project_path(output),
                  finished_at=datetime.now(timezone.utc).isoformat(),
                  data_config=_drop_vocal_fields(source_report['data_config']),
                  dataset_config=config.dataset_config, table_fingerprint=next_fingerprint, registry_hash=registry,
                  feature_storage={'format': FORMAT, 'path': relative_project_path(feature_path),
                                   'compression': None, 'arrays_precision': 'unchanged'},
                  recordings=[{**_drop_vocal_fields(record), 'singer': singer}
                              for record, singer, _ in recordings.values()],
                  warnings=[item for item in source_report['warnings'] if item['kind'] != 'no_external_vocal_evidence'])
    report['sources'] = []
    for item in source_report['sources']:
        clean_source = _drop_vocal_fields(item)
        configuration = _drop_vocal_fields(item['configuration'])
        if sources[item['name']]['source'] == 'std':
            configuration['speaker'] = sources[item['name']]['_configuration']['speaker']
        clean_source['configuration'] = configuration
        report['sources'].append(clean_source)
    report['supervision_migration'] = {
        'source_run_id': source_report['run_id'], 'source_format': FORMAT if is_indexed else 'npz',
        'migration_config_fingerprint': config_fingerprint(config),
        'source_config_fingerprint': source_report.get('config_fingerprint'),
        'registry_hash': registry, 'table_fingerprint': next_fingerprint,
        'record_counts': counts, 'frame_count': frames, 'removed_array_counts': dict(removed),
        'speaker_count_before': len(tables['speakers']), 'speaker_count_after': len(speakers),
        'merged_phrases_by_speaker': dict(changes), 'retained_non_identity_arrays_verified': True,
        'features_recomputed': False, 'historical_npz_sha_verified': bool(npz_receipts),
        'evidence': relative_project_path(evidence),
    }
    _json(stage / 'report.json', report)
    return report


def migrate_supervision(config: Config, *, output_dir=None, source_dir=None, npz_inventory=None):
    """通过正式训练检查器验收新版；Windows 占用或不一致时可回到原构建。"""
    from training.runner import inspect_prepared_data

    output = project_path(output_dir or config.training.prepared_dir, output=True)
    source = project_path(source_dir, output=True) if source_dir is not None else output
    if output == PROJECT_ROOT or source == PROJECT_ROOT or not source.is_dir():
        raise ValueError('需指定已发布的项目内准备目录')
    if source != output and (output.exists() or output.parent != source.parent):
        raise ValueError('独立迁移需要同盘同级且尚不存在的目标目录')
    if source == output and (source / 'features').is_dir():
        raise ValueError('旧 NPZ 归档请使用 --migration-source 并指定独立 --output，保留原快照')
    _existing_build_is_owned(source)
    _existing_build_is_owned(output)
    run_id = uuid4().hex
    lock = output.parent / f'.{output.name}.prepare.lock'
    stage = output.parent / f'.{output.name}.supervision-{run_id}'
    evidence = project_path(f'artifacts/supervision_migration/{run_id}', output=True)
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(run_id)
    try:
        evidence.mkdir(parents=True)
        source_report = json.loads((source / 'report.json').read_bytes(), object_pairs_hook=_unique_object)
        if (source_report.get('generator') != _GENERATOR or source_report.get('status') != 'ready'
                or source_report.get('errors') or source_report.get('audio_spec') != config.audio):
            raise ValueError('只能迁移同一音频规格、没有错误的已发布构建')
        if source_report.get('registry_hash') == registry_hash() and source_report.get('feature_storage'):
            raise ValueError('该构建已经使用当前控制契约和集中存储')
        verification_config = deepcopy(config)
        verification_config.training.prepared_dir = relative_project_path(output)
        tables = {name: _read_table(source / f'{name}.json', name) for name in _TABLES}
        sources = {item['name']: item for item in _load_sources(config.dataset_config, None)}
        paths = [source / name for name in ('report.json', 'train.jsonl', 'valid.jsonl',
                                            *(f'{name}.json' for name in _TABLES))]
        inputs = {path: file_sha256(path) for path in paths}
        _json(evidence / 'status.json', {'status': 'writing', 'target': relative_project_path(output),
                                        'input_sha256': {path.name: sha for path, sha in inputs.items()}})
        stage.mkdir()
        report = _rewrite(verification_config, source, output, stage, source_report, sources, tables,
                          run_id, evidence, _npz_receipts(npz_inventory))
        if any(file_sha256(path) != sha for path, sha in inputs.items()):
            raise RuntimeError('迁移期间原清单、表或报告被修改')
        summary = report['supervision_migration']

        def verify(directory):
            with Progress(sum(summary['record_counts'].values()), '按训练入口验证全部特征', unit='句') as progress:
                inventory = inspect_prepared_data(verification_config, progress=lambda *_: progress.advance())
                actual = {name: len(inventory.records[name]) for name in _SPLITS}
                if actual != summary['record_counts'] or len(inventory.tables['speakers']) != summary['speaker_count_after']:
                    raise ValueError('新版正式训练入口的计数与迁移报告不一致')
                checked = inventory.metadata['data']
                if sum(sum(inventory.lengths[split]) for split in _SPLITS) != summary['frame_count']:
                    raise ValueError('验证后帧数与原始帧数不符')
                summary['container'] = checked['containers'][relative_project_path(directory / 'features.data')]
                summary['training_data_fingerprint'] = checked['fingerprint']

        _publish(stage, output, run_id, report, verify=verify)
        backup = output.parent / f'.{output.name}.previous-{run_id}'
        result = {'status': 'passed', **summary, 'output': relative_project_path(output),
                  'source': relative_project_path(source), 'backup_retained': backup.exists(),
                  'backup': relative_project_path(backup) if backup.exists() else None}
        _json(evidence / 'status.json', result)
        return result
    except (Exception, KeyboardInterrupt) as error:
        _json(evidence / 'failure.json', {'type': type(error).__name__, 'message': str(error),
                                         'stage': relative_project_path(stage)})
        raise
    finally:
        # 失败候选保留在本次独有路径，正式构建由发布器负责恢复。锁只由其所有者释放。
        try:
            if lock.read_text(encoding='utf-8') == run_id:
                lock.unlink()
        except FileNotFoundError:
            pass
