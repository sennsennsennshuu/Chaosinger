"""单文件 HDF5 特征缓存；旧 NPZ 缓存只通过显式、已验证的导入接口迁入。

同一进程、同一 context 的实例共用一个后端、一个 HDF5 句柄及一把 RLock。
进程锁覆盖整个句柄寿命；调用方必须先结束并 join worker，再关闭本轮各实例引用。
close_all 会关闭当前进程的全部后端，不能用于单轮 prepare 的局部资源回收；
它只供显式全局清理、隔离测试及进程退出使用，避免影响其他输出目录的任务。
缓存内部 UID 固定为 key 的 SHA256，原始 item 不补写 UID 等清单字段。
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import threading
from typing import Any
from uuid import uuid4

from filelock import FileLock, Timeout
import h5py
import numpy as np

from training.data import validate_feature_arrays
from utils.indexed_datasets import FORMAT, feature_digest


_HEX64 = re.compile(r'[0-9a-f]{64}\Z')
_FILE_ATTRIBUTES = {'format', 'cache_kind', 'schema_version', 'context_sha256', 'context_json'}
_ENTRY_ATTRIBUTES = {'schema_version', 'context_sha256', 'key_sha256', 'uid',
                     'arrays_sha256', 'item_json', 'entry_sha256'}
_BACKENDS_LOCK = threading.RLock()
_BACKENDS: dict[str, _Backend] = {}


class CacheBusyError(RuntimeError):
    """另一个进程持有缓存；拒绝并发打开，不能把协调失败伪装成可写 miss。"""


def _canonical_json(value: Any) -> bytes:
    """与旧缓存逐字节相同的 JSON 编码；拒绝 object、非字符串键及非有限值。"""
    def check(node: Any) -> None:
        if isinstance(node, dict):
            if any(not isinstance(key, str) for key in node):
                raise ValueError('缓存 JSON 的键必须是字符串')
            for child in node.values():
                check(child)
        elif isinstance(node, list):
            for child in node:
                check(child)
        elif node is not None and type(node) not in (str, bool, int, float):
            raise ValueError('缓存身份和条目只接受 JSON 类型')

    check(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    """禁止重复 JSON 字段覆盖已经验证的 item 含义。"""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('缓存 JSON 包含重复字段')
        result[key] = value
    return result


def _key_hash(key: dict) -> str:
    if not isinstance(key, dict):
        raise ValueError('缓存 key 必须是字典')
    return hashlib.sha256(_canonical_json(key)).hexdigest()


def _check_hash(value: Any) -> str:
    if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
        raise ValueError('缓存 key 哈希必须是 64 位小写十六进制 SHA256')
    return value


def _plain_name(value: Any) -> str:
    """数组名只能是组内的单层名字，不能解释为 HDF5 路径。"""
    if (not isinstance(value, str) or not value or value in ('.', '..')
            or any(char in value for char in ('/', '\\', ':', '\x00'))):
        raise ValueError('缓存数组名不能包含路径或空字符')
    return value


def _numeric_array(value: Any) -> None:
    """只收原生数值 ndarray；不调用对象转换、pickle 或结构化类型适配。"""
    if (not isinstance(value, np.ndarray) or np.ma.isMaskedArray(value) or value.dtype.hasobject
            or value.dtype.fields is not None or value.dtype.subdtype is not None
            or value.dtype.metadata or value.dtype.kind not in 'biufc'):
        raise ValueError('缓存数组必须是不含 object 的普通数值 ndarray')


def _validate_item(arrays: dict[str, np.ndarray], item: dict, num_mels: int) -> None:
    if not isinstance(item, dict):
        raise ValueError('缓存 item 必须是字典')
    if type(item.get('num_frames')) is not int or item['num_frames'] < 1:
        raise ValueError('缓存 item.num_frames 必须是正整数')
    # 旧准备器在缓存提交之后才给 item 添加清单 UID，迁移必须保留这一原始 JSON。
    # 如来源已经包含 UID，则仍严格检查其类型；缓存 UID 另由 key 哈希完整绑定。
    if 'uid' in item and (not isinstance(item['uid'], str) or not item['uid'].strip()
                          or '\x00' in item['uid']):
        raise ValueError('缓存 item.uid 必须是非空字符串')
    validate_feature_arrays(arrays, expected_frames=item['num_frames'], expected_mels=num_mels)
    if 'num_tokens' in item and (type(item['num_tokens']) is not int
                                 or item['num_tokens'] != len(arrays['tokens'])):
        raise ValueError('缓存 item.num_tokens 与真实 tokens 不一致')


def _hard_child(parent: h5py.Group, name: str, expected: type) -> Any:
    """先检查链接类型，再访问对象，绝不让 h5py 自动跟随软链接或外部链接。"""
    link = parent.get(name, getlink=True)
    if link is None:
        raise KeyError(name)
    if not isinstance(link, h5py.HardLink):
        raise ValueError('HDF5 缓存不允许软链接或外部链接')
    child = parent[name]
    if not isinstance(child, expected):
        raise ValueError('HDF5 缓存对象类型不符')
    return child


class _SafePaths:
    """固定根、全部祖先、版本目录与文件身份；检查不会解析或跟随重解析点。"""

    def __init__(self, root: Path, context_sha256: str):
        requested = Path(root)
        if '..' in requested.parts:
            raise ValueError('缓存根不能包含上级目录跳转')
        # abspath 只做词法绝对化，不能用 resolve 将输入链接洗成普通路径。
        self.root = Path(os.path.abspath(requested))
        self.directory = self.root / context_sha256
        self.path = self.directory / 'features.data'
        self.lock_path = self.directory / 'features.data.lock'
        self.directories = (*reversed(self.directory.parents), self.directory)
        self.identities: dict[Path, tuple[int, int]] = {}
        self.file_identity: tuple[int, int] | None = None
        self.check_directories()

    @staticmethod
    def _info(path: Path, *, directory: bool) -> os.stat_result:
        info = path.lstat()
        reparse = getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)
        ordinary = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
        if not ordinary or stat.S_ISLNK(info.st_mode) or reparse:
            raise ValueError('缓存路径不是普通目录/文件或包含重解析点')
        if not directory and getattr(info, 'st_nlink', 1) > 1:
            raise ValueError('缓存文件不能通过硬链接共享外部文件身份')
        return info

    def check_directories(self, *, create: bool = False) -> bool:
        """每次 IO 都核对既有目录身份；只读 miss 从不调用 mkdir。"""
        for directory in self.directories:
            try:
                info = self._info(directory, directory=True)
            except FileNotFoundError:
                if directory in self.identities:
                    raise ValueError('缓存目录已被移除或替换') from None
                if not create:
                    return False
                directory.mkdir(exist_ok=True)
                info = self._info(directory, directory=True)
            identity = (info.st_dev, info.st_ino)
            previous = self.identities.setdefault(directory, identity)
            if previous != identity:
                raise ValueError('缓存目录身份已变化')
        return True

    def check_file(self) -> os.stat_result | None:
        try:
            info = self._info(self.path, directory=False)
        except FileNotFoundError:
            if self.file_identity is not None:
                raise ValueError('已打开的缓存文件已被移除') from None
            return None
        if self.file_identity is not None and (info.st_dev, info.st_ino) != self.file_identity:
            raise ValueError('缓存文件身份已变化')
        return info

    def check_lock(self) -> None:
        try:
            self._info(self.lock_path, directory=False)
        except FileNotFoundError:
            pass


class _Backend:
    """进程级共享资源；所有 HDF5 操作（包括关闭）都必须持有 lock。"""

    def __init__(self, paths: _SafePaths, context_json: str, context_sha256: str, num_mels: int):
        self.paths = paths
        self.context_json = context_json
        self.context_sha256 = context_sha256
        self.num_mels = num_mels
        self.pid = os.getpid()
        self.lock = threading.RLock()
        self.references = 0
        self.closed = False
        self.handle: h5py.File | None = None
        self.process_lock: FileLock | None = None

    def check_live(self) -> None:
        if self.pid != os.getpid():
            raise RuntimeError('缓存句柄不能跨进程继承；请在子进程独立创建缓存')
        if self.closed:
            raise RuntimeError('缓存后端已经关闭，请创建新实例')

    def open(self, *, create: bool) -> h5py.File | None:
        self.check_live()
        if not self.paths.check_directories(create=create):
            return None
        info = self.paths.check_file()
        if self.handle is not None:
            self.paths.check_lock()
            self._validate_file(self.handle)
            return self.handle
        if info is None and not create:
            return None
        self.paths.check_lock()
        process_lock = FileLock(str(self.paths.lock_path), timeout=0, thread_local=False)
        try:
            process_lock.acquire(timeout=0)
        except Timeout as error:
            raise CacheBusyError('另一个进程正在使用 features.data，拒绝并发读写') from error
        handle = None
        try:
            # 在获取锁后重新检查所有路径，不能使用等待前的存在性或文件身份。
            self.paths.check_directories()
            self.paths.check_lock()
            info = self.paths.check_file()
            if info is None and not create:
                return None
            handle = h5py.File(self.paths.path, 'x' if info is None else 'r+')
            after = self.paths.check_file()
            if after is None or (info is not None and (info.st_dev, info.st_ino) != (after.st_dev, after.st_ino)):
                raise ValueError('缓存文件在打开期间被替换')
            if info is None:
                handle.attrs.update(format=FORMAT, cache_kind='preprocessing-feature-cache',
                                    schema_version=1, context_sha256=self.context_sha256,
                                    context_json=self.context_json)
                handle.create_group('entries')
                handle.create_group('transactions')
                handle.flush()
            self._validate_file(handle)
            self.paths.file_identity = (after.st_dev, after.st_ino)
            self.handle, self.process_lock = handle, process_lock
            return handle
        finally:
            if self.handle is not handle or handle is None:
                if handle is not None:
                    handle.close()
                process_lock.release()

    def _validate_file(self, handle: h5py.File) -> None:
        attrs = handle.attrs
        if (set(attrs) != _FILE_ATTRIBUTES or attrs['format'] != FORMAT
                or attrs['cache_kind'] != 'preprocessing-feature-cache'
                or isinstance(attrs['schema_version'], (bool, np.bool_))
                or not isinstance(attrs['schema_version'], (int, np.integer))
                or attrs['schema_version'] != 1
                or attrs['context_sha256'] != self.context_sha256
                or attrs['context_json'] != self.context_json):
            raise ValueError('HDF5 缓存格式或 file context 不符')
        _hard_child(handle, 'entries', h5py.Group)
        _hard_child(handle, 'transactions', h5py.Group)

    def read_entry(self, group: h5py.Group, key_hash: str) -> tuple[dict[str, np.ndarray], dict]:
        """先验收身份和 JSON SHA，再只读取无过滤器、无外部存储的数值数组。"""
        attrs = group.attrs
        if (set(attrs) != _ENTRY_ATTRIBUTES
                or isinstance(attrs['schema_version'], (bool, np.bool_))
                or not isinstance(attrs['schema_version'], (int, np.integer))
                or attrs['schema_version'] != 1
                or attrs['context_sha256'] != self.context_sha256
                or attrs['key_sha256'] != key_hash or attrs['uid'] != key_hash):
            raise ValueError('缓存条目 SHA 身份或 UID 不符')
        arrays_sha256 = _check_hash(attrs['arrays_sha256'])
        item_json = attrs['item_json']
        if not isinstance(item_json, str):
            raise ValueError('缓存 item_json 必须是 UTF-8 JSON 字符串')
        item = json.loads(item_json, object_pairs_hook=_unique_object)
        if _canonical_json(item).decode('utf-8') != item_json:
            raise ValueError('缓存 item JSON 不是唯一 canonical 编码')
        receipt = self._receipt(key_hash, arrays_sha256, item)
        if _check_hash(attrs['entry_sha256']) != hashlib.sha256(_canonical_json(receipt)).hexdigest():
            raise ValueError('缓存条目 JSON/数组收据 SHA 不匹配')
        array_group = _hard_child(group, 'arrays', h5py.Group)
        if set(group) != {'arrays'}:
            raise ValueError('缓存条目包含额外对象')
        arrays = {}
        for name in array_group:
            _plain_name(name)
            dataset = _hard_child(array_group, name, h5py.Dataset)
            # 外部 raw 存储及 virtual dataset 即使表现为普通 dataset 也能读取根外文件。
            # 检查过滤器必须早于 dataset[()]，防止压缩或第三方过滤器参与读取。
            if (dataset.is_virtual or dataset.external
                    or dataset.id.get_create_plist().get_nfilters() != 0):
                raise ValueError('缓存数组不能压缩或引用外部/虚拟存储')
            if (dataset.dtype.hasobject or dataset.dtype.fields is not None or dataset.dtype.metadata
                    or dataset.dtype.kind not in 'biufc'):
                raise ValueError('缓存 dataset 不是普通数值数组')
            # 使用 dataset 自身 dtype 分配目标。dataset[()] 对零维外端序数据
            # 会返回本机端序 scalar，丢失 dtype/字节身份，不能用于精确缓存读回。
            if dataset.shape is None:
                raise ValueError('缓存数组不能是 HDF5 null dataspace')
            value = np.empty(dataset.shape, dtype=dataset.dtype)
            if value.size:
                dataset.read_direct(value)
            _numeric_array(value)
            arrays[name] = value
        if feature_digest(arrays) != arrays_sha256:
            raise ValueError('缓存数组 digest 不匹配')
        _validate_item(arrays, item, self.num_mels)
        # 每次解析得到独立 item；不能缓存并返回可被调用方原地修改的共享字典。
        return arrays, item

    def _receipt(self, key_hash: str, arrays_sha256: str, item: dict) -> dict:
        return {'schema_version': 1, 'format': FORMAT, 'context_sha256': self.context_sha256,
                'key_sha256': key_hash, 'uid': key_hash, 'arrays_sha256': arrays_sha256, 'item': item}

    @staticmethod
    def _link_value(parent: h5py.Group, name: str) -> Any:
        """为回滚保留链接；外部/软链接只复制链接描述，绝不解引用其目标。"""
        link = parent.get(name, getlink=True)
        if link is None:
            return None
        return parent[name] if isinstance(link, h5py.HardLink) else link

    def write_entry(self, key_hash: str, arrays: dict[str, np.ndarray], item: dict,
                    item_json: str, arrays_sha256: str) -> None:
        handle = self.open(create=True)
        entries = _hard_child(handle, 'entries', h5py.Group)
        transactions = _hard_child(handle, 'transactions', h5py.Group)
        token = uuid4().hex
        transaction = transactions.create_group(token)
        changed = False
        committed = False
        rollback_ok = True
        try:
            transaction.attrs['key_sha256'] = key_hash
            candidate = transaction.create_group('candidate')
            candidate.attrs.update(schema_version=1, context_sha256=self.context_sha256,
                                   key_sha256=key_hash, uid=key_hash, arrays_sha256=arrays_sha256,
                                   item_json=item_json,
                                   entry_sha256=hashlib.sha256(_canonical_json(
                                       self._receipt(key_hash, arrays_sha256, item))).hexdigest())
            stored = candidate.create_group('arrays')
            for name, value in arrays.items():
                stored.create_dataset(name, data=value, chunks=None, compression=None,
                                      shuffle=False, fletcher32=False)
            handle.flush()
            # 真正读回已写入的 dataset 并执行全部合同；不能用写入前的内存冒充验收。
            self.read_entry(candidate, key_hash)
            previous = self._link_value(entries, key_hash)
            if previous is not None:
                transaction['previous'] = previous
            handle.flush()
            # 旧链接有独立备份后才移除。整个提交和回滚期间持有同一 RLock，读者无窗口。
            changed = True
            if entries.get(key_hash, getlink=True) is not None:
                del entries[key_hash]
            handle.move(candidate.name, f'/entries/{key_hash}')
            handle.flush()
            committed = True
        except BaseException:
            if changed:
                try:
                    if entries.get(key_hash, getlink=True) is not None:
                        del entries[key_hash]
                    previous = self._link_value(transaction, 'previous')
                    if previous is not None:
                        # 回滚不用 move，单次 move 故障不能顺带阻断旧链接恢复。
                        entries[key_hash] = previous
                    handle.flush()
                except BaseException:
                    # 极端 IO 故障时保留备份 group，不能清掉恢复旧条目的最后依据。
                    rollback_ok = False
                    raise
            raise
        finally:
            if committed or rollback_ok:
                try:
                    del transactions[token]
                    handle.flush()
                except Exception:
                    # 清理错误不能覆盖原异常，也不能把已成功提交的条目改报为失败。
                    pass

    def close(self) -> None:
        self.check_live()
        try:
            if self.handle is not None:
                self.handle.close()
        finally:
            # 若 HDF5 仍活着就不能放走进程锁，让第二个 writer 闯入。
            if self.handle is None or not self.handle.id.valid:
                self.handle = None
                if self.process_lock is not None:
                    self.process_lock.release()
                    self.process_lock = None
                self.closed = True


class FeatureCache:
    """可恢复缓存 API；load 的损坏/身份/合同错误计 miss，save 错误显式抛出。"""

    def __init__(self, root: Path, context: dict):
        if not isinstance(context, dict):
            raise ValueError('缓存 context 必须是字典')
        snapshot = json.loads(_canonical_json(context))
        num_mels = snapshot.get('num_mels')
        if type(num_mels) is not int or num_mels < 1:
            raise ValueError('缓存 context.num_mels 必须是正整数')
        self.context_sha256 = hashlib.sha256(_canonical_json(
            {'schema_version': 1, 'context': snapshot})).hexdigest()
        context_json = _canonical_json(snapshot).decode('utf-8')
        paths = _SafePaths(root, self.context_sha256)
        self.root = paths.root
        self.hits = 0
        self.misses = 0
        self._closed = False
        self._registry_key = os.path.normcase(str(paths.path))
        with _BACKENDS_LOCK:
            backend = _BACKENDS.get(self._registry_key)
            if backend is None:
                backend = _Backend(paths, context_json, self.context_sha256, num_mels)
                _BACKENDS[self._registry_key] = backend
            if backend.context_json != context_json:
                raise ValueError('同一缓存路径不能绑定不同 context')
            with backend.lock:
                backend.check_live()
                backend.references += 1
                self._backend = backend

    def load(self, key: dict) -> tuple[dict[str, np.ndarray], dict] | None:
        """任何损坏均回退；进程争用显式报错，避免调用方继续当成普通可写 miss。"""
        with self._backend.lock:
            try:
                self._check_open()
                key_hash = _key_hash(key)
                handle = self._backend.open(create=False)
                if handle is None:
                    raise KeyError(key_hash)
                entries = _hard_child(handle, 'entries', h5py.Group)
                result = self._backend.read_entry(_hard_child(entries, key_hash, h5py.Group), key_hash)
            except CacheBusyError:
                raise
            except Exception:
                self.misses += 1
                return None
            self.hits += 1
            return result

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError('FeatureCache 实例已经关闭')
        self._backend.check_live()

    def save(self, key: dict, arrays: dict[str, np.ndarray], item: dict) -> None:
        self.import_verified(_key_hash(key), arrays, item)

    def import_verified(self, key_hash: str, arrays: dict[str, np.ndarray], item: dict) -> None:
        """按已验证来源的 key 哈希迁移；来源证明由调用方负责，绝不构造 raw key。"""
        key_hash = _check_hash(key_hash)
        if not isinstance(item, dict) or not isinstance(arrays, dict):
            raise ValueError('缓存 arrays 和 item 必须是字典')
        item_json = _canonical_json(item).decode('utf-8')
        snapshot = json.loads(item_json)
        copied = {}
        for name, value in arrays.items():
            _plain_name(name)
            _numeric_array(value)
            # 独立、连续的快照保留标量和空数组形状，也隔离调用方后续的原地修改。
            copied[name] = np.array(value, copy=True, order='C', subok=False)
        _validate_item(copied, snapshot, self._backend.num_mels)
        # 共享格式摘要还会拒绝扩展精度、enum/vlen/ref 等非标准 dtype；在打开文件前完成。
        arrays_sha256 = feature_digest(copied)
        with self._backend.lock:
            self._check_open()
            self._backend.write_entry(key_hash, copied, snapshot, item_json, arrays_sha256)

    def close(self) -> None:
        """释放本实例引用；最后一个引用关闭共享句柄和跨进程锁，可重复调用。"""
        with _BACKENDS_LOCK, self._backend.lock:
            if self._closed:
                return
            if not self._backend.closed:
                if self._backend.references == 1:
                    self._backend.close()
                    if _BACKENDS.get(self._registry_key) is self._backend:
                        del _BACKENDS[self._registry_key]
                self._backend.references -= 1
            self._closed = True

    @classmethod
    def close_all(cls) -> None:
        """关闭本进程全部后端；先 join 所有相关 worker，旧实例不会重新打开。

        常规 prepare 应逐个 close 本轮实例。这里的作用域包括其他输出目录，
        仅用于明确要求的全局释放、测试隔离或进程退出。
        """
        with _BACKENDS_LOCK:
            errors = []
            for key, backend in list(_BACKENDS.items()):
                with backend.lock:
                    try:
                        backend.close()
                    except Exception as error:
                        errors.append(error)
                    if backend.closed:
                        backend.references = 0
                        del _BACKENDS[key]
            if errors:
                raise RuntimeError('关闭缓存后端失败，仍存活的句柄保留进程锁') from errors[0]

    def __enter__(self) -> FeatureCache:
        self._check_open()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def close_all() -> None:
    """模块级全局关闭入口；与 FeatureCache.close_all 的进程作用域相同。"""
    FeatureCache.close_all()


atexit.register(close_all)
