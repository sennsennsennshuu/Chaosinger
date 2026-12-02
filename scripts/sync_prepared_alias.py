"""把历史二值化位置指向已全量验收的新容器，保持历史 NPZ 的字节不变。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import gzip
import json
from itertools import zip_longest
from pathlib import Path
import shutil
from uuid import uuid4

from basics.config import PROJECT_ROOT, project_path
from preprocessing.migrate_supervision import _drop_vocal_fields, _identity_plan
from preprocessing.pipeline import _load_sources, _remove_build_tree
from training.data import PreparedDataset, _read_table
from utils.checkpoint import file_sha256
from utils.progress import Progress
from scripts.relocate_prepared import _ordinary, _json

_TABLES = ('vocabulary', 'speakers', 'languages')
_METADATA = ('train.jsonl', 'valid.jsonl', 'report.json', *(f'{name}.json' for name in _TABLES))


def _relative(path):
    return path.relative_to(PROJECT_ROOT).as_posix()


def _invariant(row):
    value = _drop_vocal_fields(row)
    for field in ('singer', 'tables', 'registry_hash', 'table_fingerprint', 'feature',
                  'feature_format', 'feature_index', 'feature_sha256', 'feature_bytes'):
        value.pop(field, None)
    metadata = _drop_vocal_fields(value['metadata'])
    metadata.pop('speaker_resolution', None)
    configuration = dict(metadata['dataset_configuration'])
    configuration.pop('speaker', None)
    metadata['dataset_configuration'] = _drop_vocal_fields(configuration)
    value['metadata'] = metadata
    return value


def sync_prepared_alias(source, published, receipt):
    """只更新历史目录内六个元数据文件，全部实际特征由唯一正式容器提供。"""
    old = project_path(source, output=True)
    current = project_path(published, output=True)
    evidence = project_path(receipt, output=True)
    if old == current or old.parent != current.parent or evidence.is_relative_to(old) or evidence.is_relative_to(current):
        raise ValueError('历史/正式工程须为同级，回执位于两套数据之外')
    old_id = _ordinary(old, directory=True)
    _ordinary(current, directory=True)
    _ordinary(old / 'features', directory=True)
    if (old / 'features.data').exists() or evidence.exists():
        raise ValueError('只接受尚未同步的 NPZ 快照与新回执位置')
    names = {file.name for file in old.iterdir()}
    if names != {*_METADATA, 'features'}:
        raise ValueError('历史目录含非本次支持的资料，停止')
    original = json.loads((old / 'report.json').read_bytes())
    final = json.loads((current / 'report.json').read_bytes())
    migration = final['supervision_migration']
    history = json.loads(Path('artifacts/indexed_storage/completion.json').read_bytes())
    official = json.loads(project_path(migration['evidence'], output=True).joinpath('status.json').read_bytes())
    if (history['previous_build'] != _relative(old) or history['status'] != 'passed'
            or final['status'] != 'ready' or official['status'] != 'passed' or official['output'] != _relative(current)
            or migration['record_counts'] != original['manifest_counts']):
        raise ValueError('历史 NPZ 转换与正式容器发布链的回执不匹配')
    original_shas = {name: file_sha256(old / name) for name in _METADATA}
    if original_shas != {Path(path).name: value for path, value in history['source_sha256'].items()}:
        raise ValueError('历史清单、表或报告与原封存 SHA 不一致')
    inventory_path = project_path(history['inventory'], output=True)
    if file_sha256(inventory_path) != history['inventory_sha256']:
        raise ValueError('NPZ 原迁移的最终数据清单摘要不一致')
    # 既有转换逐数组证明旧 NPZ 与上一集中容器等价，v3 又证明其保留数组逐条等价。
    path_history = json.loads(Path('artifacts/test_v2_path_migration/receipt.json').read_bytes())
    official_dir = project_path(migration['evidence'], output=True)
    # 当前验收回执可能较旧，使用迁移前元数据摘要的独立原始输入记录。
    if path_history['container_sha256'] != history['container']['sha256']:
        raise ValueError('历史集中容器与正式目录迁移不属于同一数据')
    if file_sha256(current / 'features.data') != official['container']['sha256']:
        raise ValueError('当前集中数据文件与全量训练验收不符')
    with gzip.open(inventory_path, 'rt', encoding='utf-8') as handle:
        indexed_history = json.load(handle)
    if indexed_history['containers']['data/prepared/features.data'] != history['container']:
        raise ValueError('历史逐条清单与数据文件回执不一致')
    sources = {item['name']: item for item in _load_sources(final['dataset_config'], None)}
    tables = {name: _read_table(old / f'{name}.json', name) for name in _TABLES}
    recordings, expected_speakers = _identity_plan(original, tables, sources)
    if expected_speakers != _read_table(current / 'speakers.json', 'speakers'):
        raise ValueError('正式歌手表与历史来源按当前规则归并不一致')
    for name in ('vocabulary', 'languages'):
        if _read_table(current / f'{name}.json', name) != tables[name]:
            raise ValueError(f'音素或语言编号不一致：{name}')
    stage = old.parent / f'.std6-sync-{uuid4().hex}'
    stage.mkdir()
    backup = stage / 'original'
    backup.mkdir()
    evidence.parent.mkdir(parents=True, exist_ok=True)
    locks = []
    moved = []
    try:
        for directory in sorted((old, current)):
            lock = directory.parent / f'.{directory.name}.prepare.lock'
            with lock.open('x', encoding='utf-8') as handle:
                locks.append(lock)
                handle.write(stage.name)
        # 比对完整事件与原样本顺序；只允许指定的标签移除、存储更新和身份映射。
        counts = {}
        with Progress(sum(original['manifest_counts'].values()), '核对历史与正式乐句清单', unit='句') as progress:
            for split in ('train', 'valid'):
                uids = [item['uid'] for item in indexed_history['splits'][split]['features']]
                count = 0
                with (old / f'{split}.jsonl').open(encoding='utf-8-sig') as before, \
                        (current / f'{split}.jsonl').open(encoding='utf-8-sig') as after:
                    for left, right, uid in zip_longest(before, after, uids):
                        if left is None or right is None or uid is None:
                            raise ValueError(f'{split} 的历史语句覆盖与正式缓存不符')
                        a, b = json.loads(left), json.loads(right)
                        key = a['dataset'], a['metadata']['source_name']
                        if (a['uid'] != uid or b['uid'] != uid or _invariant(a) != _invariant(b)
                                or b['singer'] != recordings[key][1]):
                            raise ValueError(f'历史与正式内容或归并身份不一致：{uid}')
                        progress.advance(划分=split)
                        count += 1
                counts[split] = count
        # 清单和三张表沿用已验收字节，所有特征读取统一指向正式缓存。
        for name in _METADATA:
            if name != 'report.json':
                shutil.copyfile(current / name, stage / name)
        final['output_dir'] = _relative(old)
        final['linked_prepared'] = {'canonical_root': _relative(current),
                                    'canonical_data_sha256': official['container']['sha256'],
                                    'legacy_npz_active': False}
        _json(stage / 'report.json', final)
        if any(file_sha256(old / name) != sha for name, sha in original_shas.items()):
            raise RuntimeError('核查期间历史元数据变化')
        if old.stat().st_ino != old_id[1]:
            raise RuntimeError('核查期间历史目录身份变化')
        for name in _METADATA:
            # NTFS/exFAT 任意一步失败均恢复该元数据原文件；NPZ 目录只读保留。
            (old / name).rename(backup / name)
            moved.append(name)
            (stage / name).rename(old / name)
        for split, expected in counts.items():
            with closing(PreparedDataset(_relative(old / f'{split}.jsonl'))) as dataset:
                if len(dataset) != expected or dataset.speakers != expected_speakers:
                    raise ValueError('历史目录发布后读回计数或歌手表不符')
                for index in {0, len(dataset) // 2, len(dataset) - 1}:
                    dataset[index]
        result = {'status': 'passed', 'previous_npz_bytes_unchanged': True,
                  'updated_alias': _relative(old), 'canonical_root': _relative(current),
                  'speaker_count': len(expected_speakers), 'std_speakers': 6, 'records': counts,
                  'canonical_data': official['container'], 'original_metadata_sha256': original_shas,
                  'published_metadata_sha256': {name: file_sha256(old / name) for name in _METADATA},
                  'source_run_id': migration['source_run_id'], 'completed_at': datetime.now(timezone.utc).isoformat()}
        _json(evidence, result)
    except (Exception, KeyboardInterrupt):
        for name in reversed(moved):
            if (old / name).exists():
                (old / name).rename(stage / name)
            (backup / name).rename(old / name)
        raise
    finally:
        for lock in locks:
            if lock.read_text(encoding='utf-8') == stage.name:
                lock.unlink()
    # 历史清单已由既有压缩证据和原表 SHA 绑定，本次临时原件不再占空间。
    _remove_build_tree(stage, old.parent)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--published', required=True)
    parser.add_argument('--receipt', required=True)
    args = parser.parse_args()
    print(json.dumps(sync_prepared_alias(args.source, args.published, args.receipt), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
