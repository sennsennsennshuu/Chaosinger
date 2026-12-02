"""从零重训的持锁归档事务；不加载旧权重，不执行训练，也不删除原件。

调用方必须先获得 runner 使用的同一个 .training.lock，并在任何输出
日志/配置文件打开前进入事务。初始化成功后显式 commit，之前的异常
会恢复旧产物；失败启动产生的新文件单独保留，不覆盖旧文件。
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import json
import os
import re
import uuid

from basics.config import PROJECT_ROOT
from utils.checkpoint import contained_path, file_sha256


_FILES = (
    re.compile(r'^step_\d{9,}_[0-9a-f]{32}\.pt$'),
    re.compile(r'^diagnostic_[0-9a-f]{32}\.pt$'),
    re.compile(r'^training_\d{8}T\d{6}_[0-9a-f]{8}\.jsonl$'),
    re.compile(r'^events\.out\.tfevents\..+$'),
)
# 仅收纳训练器的约定命名空间；未识别的用户附件保留在原地。
_DIRECTORIES = frozenset(('lightning_logs', 'tensorboard', 'previews', 'validation', 'async_validation'))
_NAMES = frozenset(('config.yaml', 'latest.json', 'retention.json'))


def validate_start_modes(*, restart: bool = False, resume: str | Path | None = None,
                         finetune_enabled: bool = False) -> None:
    """重训、恢复和微调的模式错误必须在任何文件写入之前暴露。"""
    if type(restart) is not bool or type(finetune_enabled) is not bool:
        raise ValueError('restart/finetune_enabled 必须为布尔值')
    if restart and resume is not None:
        raise ValueError('--reset 与 --resume 互斥；重新训练不能恢复旧状态')
    if restart and finetune_enabled:
        raise ValueError('--reset 必须从零初始化；请先关闭 finetune_enabled')


def _plain(path: Path) -> None:
    """归档不跟随符号链接、Windows junction 或重解析点。"""
    if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
        raise ValueError(f'重训归档拒绝链接：{path.name}')
    attributes = getattr(path.lstat(), 'st_file_attributes', 0)
    if attributes & 0x400:  # FILE_ATTRIBUTE_REPARSE_POINT，包括非 junction 类型。
        raise ValueError(f'重训归档拒绝重解析点：{path.name}')


def _directory(output_dir: str | Path) -> Path:
    root = contained_path(output_dir)
    lexical = PROJECT_ROOT / str(output_dir)
    # contained_path 已检查项目边界；这里额外禁止项目内目录链接重定向。
    cursor = lexical
    while cursor != PROJECT_ROOT:
        if cursor.exists() or cursor.is_symlink():
            _plain(cursor)
        cursor = cursor.parent
        if not cursor.is_relative_to(PROJECT_ROOT):
            raise ValueError('重训路径不能包含上级目录')
    if root.exists() and not root.is_dir():
        raise ValueError('重训 output_dir 必须是目录')
    return root


def _owned(path: Path) -> bool:
    if path.name in _NAMES or any(pattern.fullmatch(path.name) for pattern in _FILES):
        return True
    return path.name in _DIRECTORIES and path.is_dir()


def _inventory(path: Path) -> list[dict[str, Any]]:
    """流式摘要绑定归档前后原字节；不反序列化权重、不消耗训练 RNG。"""
    result = []
    _plain(path)
    children = [path]
    while children:
        item = children.pop()
        _plain(item)
        if item.is_dir():
            children.extend(sorted(item.iterdir(), reverse=True))
        elif item.is_file():
            result.append({'path': item.relative_to(path.parent).as_posix(),
                           'bytes': item.stat().st_size, 'sha256': file_sha256(item)})
        else:
            raise ValueError(f'归档中含非普通文件：{item.name}')
    return sorted(result, key=lambda row: row['path'])


def restart_plan(output_dir: str | Path) -> dict[str, Any]:
    """只读预览；即使 output_dir 不存在也不会 mkdir、加锁或写收据。"""
    root = _directory(output_dir)
    entries, retained = [], []
    for child in sorted(root.iterdir()) if root.exists() else []:
        if child.name in ('.training.lock', '.restarts'):
            _plain(child)
            continue
        if _owned(child):
            _plain(child)
            entries.append({'name': child.name, 'files': _inventory(child)})
        else:
            retained.append(child.name)
    return {'format': 'chaosinger.restart.v1', 'output_dir': root.relative_to(PROJECT_ROOT).as_posix(),
            'entries': entries, 'retained': retained,
            'archive_bytes': sum(row['bytes'] for entry in entries for row in entry['files']),
            'initial_step': 0, 'restore_previous_state': False}


def _assert_lock(lock: Any, root: Path) -> None:
    """核对锁句柄/文件身份，再用第二个句柄确认 OS 排他锁确实已持有。"""
    handle = getattr(lock, 'handle', None)
    expected = root / '.training.lock'
    if (handle is None or handle.closed or Path(handle.name).resolve() != expected
            or not expected.is_file()):
        raise RuntimeError('重训归档必须持有此 output_dir 的 _RunLock')
    _plain(expected)
    actual, opened = expected.stat(), os.fstat(handle.fileno())
    if (actual.st_dev, actual.st_ino) != (opened.st_dev, opened.st_ino):
        raise RuntimeError('训练锁的路径与打开句柄不一致')
    with expected.open('r+b') as probe:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(probe.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return
        else:
            if os.name == 'nt':
                msvcrt.locking(probe.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
    raise RuntimeError('训练锁句柄存在，但并未持有 OS 排他锁')


def _check_validation_idle(root: Path) -> None:
    """重训不能把活动队列移到别处，更不能让旧结果落进新 run。

    独立验证不持训练锁，故额外核对其 OS 锁及全部任务的终态／发布凭据。
    不等待旧验证：尚未排空时应保留当前实验，或选择新的实验名开始。
    """
    queue = root / 'async_validation'
    if not queue.exists():
        return
    _plain(queue)
    lock = queue / '.consumer.lock'
    if lock.exists():
        _plain(lock)
        with lock.open('r+b') as handle:
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError('独立验证仍在运行；请待其结束后重训此目录，或改用新的实验名') from error
            else:
                if os.name == 'nt':
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    for job in (queue / 'jobs').glob('step_*/job.json'):
        directory = job.parent
        if (directory / 'superseded.json').is_file():
            continue
        result = directory / 'result.json'
        if not result.is_file():
            raise RuntimeError('独立验证队列尚未完成及发布；请先收割旧结果，或改用新的实验名')
        with result.open(encoding='utf-8') as handle:
            status = json.load(handle).get('status')
        # 失败已是明确终态，无可发布的成功媒体；保留原失败证据后允许重新开始。
        if status == 'failed':
            continue
        if status != 'passed' or not (directory / 'published.json').is_file():
            raise RuntimeError('独立验证队列尚未完成及发布；请先收割旧结果，或改用新的实验名')


def _write_json(path: Path, value: dict[str, Any]) -> None:
    """与归档同盘原子提交日志，避免半份 JSON 冒充成功状态。"""
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('x', encoding='utf-8', newline='\n') as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class RestartTransaction:
    """显式 commit 的归档事务；不移动目录本体和仍打开的训练锁。

    archive_dir 下的 previous 保存旧运行，failed_start 保存初始化失败的
    新产物。commit 是“启动已成功”的边界，之后的训练异常不倒退新运行。
    本事务不负责模型构造；调用者须重新构造全部训练组件，禁止 _restore。
    """
    def __init__(self, output_dir: str | Path, run_lock: Any = None, *, dry_run: bool = False):
        if type(dry_run) is not bool:
            raise ValueError('dry_run 必须为布尔值')
        self.output_dir, self.run_lock, self.dry_run = output_dir, run_lock, dry_run
        self.root = _directory(output_dir)
        self.plan: dict[str, Any] | None = None
        self.archive_dir: Path | None = None
        self.committed = False
        self.moved: list[str] = []
        self.state = 'new'

    def _journal(self, status: str, **extra: Any) -> None:
        if self.archive_dir is not None:
            _write_json(self.archive_dir / 'journal.json', {
                'format': 'chaosinger.restart.v1', 'status': status,
                'output_dir': self.root.relative_to(PROJECT_ROOT).as_posix(),
                'moved': list(self.moved), 'committed': self.committed, **extra})

    def __enter__(self) -> RestartTransaction:
        if self.state != 'new':
            raise RuntimeError('重训归档事务不能重复进入')
        if not self.dry_run:
            _assert_lock(self.run_lock, self.root)
            _check_validation_idle(self.root)
        self.plan = restart_plan(self.output_dir)
        if self.dry_run:
            self.state = 'dry_run'
            return self
        # 历史归档保留且不参与 checkpoint 保留数量清理；不覆盖同名历史。
        archives = self.root / '.restarts'
        if archives.exists() or archives.is_symlink():
            _plain(archives)
        self.archive_dir = archives / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex}'
        self.archive_dir.mkdir(parents=True, exist_ok=False)
        (self.archive_dir / 'previous').mkdir()
        self.state = 'archiving'
        try:
            _write_json(self.archive_dir / 'plan.json', self.plan)
            self._journal('archiving')
            for entry in self.plan['entries']:
                source = self.root / entry['name']
                if _inventory(source) != entry['files']:
                    raise RuntimeError(f'旧产物在归档前发生变化：{source.name}')
                self._journal('archiving', pending=entry['name'])
                os.replace(source, self.archive_dir / 'previous' / source.name)
                self.moved.append(source.name)
                self._journal('archiving')
            self.state = 'prepared'
            self._journal('prepared')
            return self
        except BaseException:
            self.rollback()
            raise

    def commit(self) -> dict[str, Any]:
        """在新模型、优化器等构造及配置发布成功之后、首步更新之前调用。"""
        if self.state != 'prepared' or self.dry_run:
            raise RuntimeError('只有已准备完成的真实重训事务才能 commit')
        _assert_lock(self.run_lock, self.root)
        for entry in self.plan['entries']:
            if _inventory(self.archive_dir / 'previous' / entry['name']) != entry['files']:
                raise RuntimeError(f'归档原字节校验失败：{entry["name"]}')
        # 先提交收据，成功后改变内存标志；磁盘写失败仍可安全回滚。
        self._journal('committed', committed=True)
        self.committed = True
        self.state = 'committed'
        return {'restart': True, 'archive': self.archive_dir.relative_to(PROJECT_ROOT).as_posix(),
                'initial_step': 0, 'archived_bytes': self.plan['archive_bytes']}

    def rollback(self) -> None:
        """启动失败时收走新产物，恢复旧产物；任何一份字节都不删除。"""
        if self.dry_run or self.archive_dir is None or self.committed or self.state == 'rolled_back':
            return
        _assert_lock(self.run_lock, self.root)
        previous = self.archive_dir / 'previous'
        # 检查磁盘而非只用 moved 列表，涵盖 rename 已成功但 journal 未写完。
        saved = {entry['name']: entry for entry in self.plan['entries']
                 if (previous / entry['name']).exists()}
        for name, entry in saved.items():
            if _inventory(previous / name) != entry['files']:
                raise RuntimeError(f'回滚前旧归档摘要不符，停止覆盖：{name}')
        generated = [child for child in self.root.iterdir()
                     if _owned(child) and (child.name in saved or child.name not in
                        {entry['name'] for entry in self.plan['entries']})]
        if generated:
            failed = self.archive_dir / 'failed_start'
            failed.mkdir(exist_ok=True)
            for child in generated:
                _inventory(child)  # 明确拒绝任何运行中新增的链接。
                os.replace(child, failed / child.name)
        for name in saved:
            os.replace(previous / name, self.root / name)
        self.state = 'rolled_back'
        self._journal('rolled_back')

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if self.dry_run:
            return False
        if not self.committed:
            self.rollback()
            if exc_type is None:
                raise RuntimeError('重训初始化未显式 commit；旧运行已回滚')
        return False
