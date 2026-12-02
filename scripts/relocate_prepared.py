"""迁移已准备工程的目录及活动路径，不重算音频、Mel、F0 或集中数组。

清单先流式改写到同盘暂存目录；原清单保留到真实读取验收成功。
目录发布或读取失败时恢复旧目录及旧元数据，容器始终只做同盘改名。
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
from uuid import uuid4

from basics.config import PROJECT_ROOT, project_path
from utils.checkpoint import file_sha256


TABLES = ('vocabulary', 'speakers', 'languages')
METADATA = ('train.jsonl', 'valid.jsonl', 'report.json')
FILES = {*METADATA, *(f'{name}.json' for name in TABLES), 'features.data'}


def _relative(path: Path) -> str:
    """所有清单和收据仅保存相对项目根的路径。"""
    return path.relative_to(PROJECT_ROOT).as_posix()


def _ordinary(path: Path, *, directory: bool = False):
    """移动前拒绝链接/重解析点，避免目录改名越出项目真实根。"""
    value = path.lstat()
    correct_type = stat.S_ISDIR(value.st_mode) if directory else stat.S_ISREG(value.st_mode)
    if not correct_type or getattr(value, 'st_file_attributes', 0) & 0x400:
        raise ValueError(f'只能迁移项目内普通文件或目录：{_relative(path)}')
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns


def _json(path: Path, value):
    with path.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        handle.write('\n')


def _content_digest(row, digest):
    """只排除本次允许变更的路径；完整标注、数组摘要及身份都参与等价校验。"""
    value = {key: item for key, item in row.items() if key not in ('feature', 'tables')}
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    digest.update(len(payload).to_bytes(8, 'little'))
    digest.update(payload)


def _rewrite(source: Path, output: Path, old: Path, new: Path):
    count = 0
    digest = hashlib.sha256()
    old_tables = {name: _relative(old / f'{name}.json') for name in TABLES}
    new_tables = {name: _relative(new / f'{name}.json') for name in TABLES}
    with source.open(encoding='utf-8-sig') as reader, output.open('w', encoding='utf-8', newline='\n') as writer:
        for line in reader:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('feature') != _relative(old / 'features.data'):
                raise ValueError('清单特征路径不属于待迁工程')
            if row.get('tables', old_tables) != old_tables:
                raise ValueError('清单映射表不属于待迁工程')
            _content_digest(row, digest)
            row['feature'] = _relative(new / 'features.data')
            if 'tables' in row:
                row['tables'] = new_tables
            writer.write(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
            count += 1
    return {'count': count, 'non_path_sha256': digest.hexdigest()}


def _verify(directory: Path, expected):
    """全清单复算等价摘要，并通过正式 Dataset 读取两划分首/中/末真实条目。"""
    from training.data import PreparedDataset

    for split in ('train', 'valid'):
        dataset = PreparedDataset(_relative(directory / f'{split}.jsonl'))
        try:
            digest = hashlib.sha256()
            for row in dataset.records:
                if row['feature'] != _relative(directory / 'features.data'):
                    raise ValueError('迁移后仍有失效特征路径')
                _content_digest(row, digest)
            actual = {'count': len(dataset), 'non_path_sha256': digest.hexdigest()}
            if actual != expected[split]:
                raise ValueError('迁移改变了清单顺序、标注、身份或完整性字段')
            for index in sorted({0, len(dataset) // 2, len(dataset) - 1}):
                dataset[index]
        finally:
            dataset.close()


def relocate_prepared(source: str, destination: str, *, receipt: str):
    old = project_path(source, output=True)
    new = project_path(destination, output=True)
    receipt_path = project_path(receipt, output=True)
    if old.parent != new.parent or old == new:
        raise ValueError('仅允许同一父目录下的工程改名')
    if new.exists() or new.is_symlink() or receipt_path.exists():
        raise FileExistsError('目标工程或本次回执已经存在，不覆盖')
    if receipt_path == old or old in receipt_path.parents or new in receipt_path.parents:
        raise ValueError('回执必须位于被迁移工程之外')
    _ordinary(old, directory=True)
    _ordinary(old.parent, directory=True)
    if {path.name for path in old.iterdir()} != FILES:
        raise ValueError('待迁工程必须只有集中 .data、清单、报告及三张固定表')
    identities = {name: _ordinary(old / name) for name in FILES}
    original_report = json.loads((old / 'report.json').read_text(encoding='utf-8'))
    if original_report.get('status') != 'ready':
        raise ValueError('只迁移已经发布 ready 的预处理工程')
    if original_report.get('feature_storage', {}).get('path') != _relative(old / 'features.data'):
        raise ValueError('报告的容器路径与源工程不符')
    source_hashes = {name: file_sha256(old / name) for name in METADATA}
    table_hashes = {name: file_sha256(old / f'{name}.json') for name in TABLES}
    stage = old.parent / f'.{new.name}.relocate-{uuid4().hex}'
    # 已解析的真实路径必须在项目内；只清理本次新建的、无链接的精确暂存树。
    stage.relative_to(PROJECT_ROOT)
    stage.mkdir()
    locks = []
    verified = False
    result = None
    try:
        with ExitStack() as stack:
            for directory in (old, new):
                lock = directory.parent / f'.{directory.name}.prepare.lock'
                handle = stack.enter_context(lock.open('x', encoding='utf-8'))
                locks.append(lock)
                handle.write(stage.name)
                handle.flush()
            print('改名迁移：流式更新完整清单', flush=True)
            splits = {split: _rewrite(old / f'{split}.jsonl', stage / f'new_{split}.jsonl', old, new)
                      for split in ('train', 'valid')}
            if {key: value['count'] for key, value in splits.items()} != original_report['manifest_counts']:
                raise ValueError('清单行数与已发布报告不符')
            revised = dict(original_report)
            revised['output_dir'] = _relative(new)
            revised['feature_storage'] = {**revised['feature_storage'], 'path': _relative(new / 'features.data')}
            revised['directory_relocation'] = {
                'source': _relative(old), 'destination': _relative(new),
                'source_metadata_sha256': source_hashes,
                'original_config_fingerprint_retained': True,
            }
            _json(stage / 'new_report.json', revised)
            if any(_ordinary(old / name) != value for name, value in identities.items()):
                raise ValueError('准备迁移期间源文件发生改变')
            if new.exists():
                raise FileExistsError('目标目录在准备期间出现，停止发布')
            print('改名迁移：同盘发布并检查真实训练读取', flush=True)
            old.rename(new)
            for name in METADATA:
                (new / name).rename(stage / name)
                (stage / f'new_{name}').rename(new / name)
            _verify(new, splits)
            if any(file_sha256(new / f'{name}.json') != value for name, value in table_hashes.items()):
                raise ValueError('固定映射表被改变')
            if _ordinary(new / 'features.data') != identities['features.data']:
                raise ValueError('特征容器的文件身份或内容大小发生改变')
            print('改名迁移：顺序读取 .data 全文件 SHA256', flush=True)
            container_sha = file_sha256(new / 'features.data')
            result = {
                'status': 'passed', 'source': _relative(old), 'destination': _relative(new),
                'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                'splits': splits, 'table_sha256': table_hashes, 'source_metadata_sha256': source_hashes,
                'published_metadata_sha256': {name: file_sha256(new / name) for name in METADATA},
                'container_sha256': container_sha, 'container_bytes': identities['features.data'][2],
                'container_file_identity_unchanged': True, 'features_recomputed': False,
                'training_started': False,
            }
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = receipt_path.with_name(receipt_path.name + '.tmp')
            _json(temporary, result)
            os.replace(temporary, receipt_path)
            verified = True
    except BaseException:
        # 回执原子替换是提交点；替换已成功后才送达的中断不能撤销已验收工程。
        if result is not None and receipt_path.is_file():
            verified = json.loads(receipt_path.read_text(encoding='utf-8')) == result
        # 先恢复原元数据，再恢复目录名；覆盖真实 rename 成功后抛中断的窗口。
        if not verified and new.exists() and not old.exists():
            for name in METADATA:
                if (stage / name).exists():
                    os.replace(stage / name, new / name)
            new.rename(old)
        raise
    finally:
        for lock in reversed(locks):
            lock.unlink()
        # 新版读取/摘要通过后才删除原清单副本；失败且已回滚时只清本次暂存。
        if stage.exists() and (verified or old.exists() and not new.exists()):
            _ordinary(stage, directory=True)
            shutil.rmtree(stage)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--receipt', required=True)
    args = parser.parse_args(argv)
    result = relocate_prepared(args.source, args.destination, receipt=args.receipt)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
