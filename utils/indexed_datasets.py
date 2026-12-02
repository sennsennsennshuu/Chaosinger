"""集中式 HDF5 特征存储：默认连续无压缩，事务提交前逐字节验收。

``path`` 就是调用方指定的 ``.data`` 文件，不自动拼接扩展名或建立目录。
根属性为 format/complete/count，已提交记录位于 records/<sha256(uid)>；
_pending 只容纳当前写事务，绝不参与已提交索引。每个字段都是独立数值 Dataset。
本模块不依赖训练代码，也不在导入时加载 h5py，便于依赖安装期间做摘要检查。
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
import hashlib
import math
import os
import re
import stat
import struct
import threading
from typing import Any
import uuid

import numpy as np


FORMAT = 'chaosinger.hdf5.features.v1'
__all__ = ['FORMAT', 'FeatureStoreError', 'FeatureFileChangedError', 'feature_digest',
           'IndexedFeatureWriter', 'IndexedFeatureReader']
WAVEFORM_DEFLATE_LEVELS = (1, 4)
WAVEFORM_CHUNK_SAMPLES = 65_536
_WAVEFORM_DEFLATE_ATTR = 'aco_waveform_deflate'
_HEX = re.compile(r'[0-9a-f]{64}\Z')
_SIZES = {'b': {1}, 'i': {1, 2, 4, 8}, 'u': {1, 2, 4, 8},
          'f': {2, 4, 8}, 'c': {8, 16}}


class FeatureStoreError(ValueError):
    """文件结构、记录身份、类型或完整性摘要不符合本格式。"""


class FeatureFileChangedError(OSError):
    """读取期间路径指向的文件身份或 stat 快照发生变化，禁止继续使用旧句柄。"""


def _hdf5():
    # 延迟导入只影响依赖加载时机；实际文件操作始终要求真实 h5py 后端。
    import h5py
    return h5py


def _key(key: str) -> str:
    if not isinstance(key, str) or _HEX.fullmatch(key) is None:
        raise FeatureStoreError('index 必须是 64 位小写十六进制 SHA256')
    return key


def _uid_key(uid: str) -> str:
    if not isinstance(uid, str) or '\x00' in uid:
        raise FeatureStoreError('uid 必须是无 NUL 的 UTF-8 字符串')
    try:
        return hashlib.sha256(uid.encode('utf-8')).hexdigest()
    except UnicodeEncodeError as exc:
        raise FeatureStoreError('uid 不能包含无法编码的 Unicode 字符') from exc


def _field(name: str) -> None:
    if (not isinstance(name, str) or not name or name in ('.', '..')
            or '/' in name or '\x00' in name):
        raise FeatureStoreError('字段名必须是非空的单级 HDF5 名称')
    try:
        name.encode('utf-8')
    except UnicodeEncodeError as exc:
        raise FeatureStoreError('字段名必须可编码为 UTF-8') from exc


def _dtype(dtype: np.dtype) -> None:
    # 只接收固定宽度的标准数值。明确拒绝对象、字符串、结构体、子数组、
    # datetime、扩展精度，以及借助 metadata 伪装成整数的 enum/vlen/ref。
    if (dtype.fields is not None or dtype.subdtype is not None or dtype.metadata
            or dtype.kind not in _SIZES or dtype.itemsize not in _SIZES[dtype.kind]
            or dtype != np.dtype(dtype.str)):
        raise FeatureStoreError(f'不支持的非标准数值 dtype: {dtype!r}')


def _arrays(arrays: Mapping[str, np.ndarray], *, copy: bool) -> dict[str, np.ndarray]:
    if not isinstance(arrays, Mapping):
        raise TypeError('arrays 必须是字段名到 np.ndarray 的 Mapping')
    result = {}
    for name, array in arrays.items():
        _field(name)
        if not isinstance(array, np.ndarray) or np.ma.isMaskedArray(array):
            raise TypeError(f'字段 {name!r} 必须是无掩码的 np.ndarray')
        _dtype(array.dtype)
        # 写入时固定一份快照，避免提交前调用方修改原数组。np.array 保持标量
        # 的 ()，与会把标量提升成 (1,) 的 ascontiguousarray 不同。
        result[name] = (np.array(array, copy=True, order='C', subok=False)
                        if copy else array)
    return result


def feature_digest(arrays: Mapping[str, np.ndarray]) -> str:
    """计算与 Mapping 顺序、数组步长无关的规范 SHA256。

    编码协议：先写 FORMAT 的 ASCII 字节与 NUL，再写字段数的 uint64 大端值；
    字段按 Python 字符串升序排列。每字段依次写 UTF-8 名称、ASCII dtype.str、
    shape、C 顺序原始字节；这四段各有 uint64 大端字节长度前缀。
    shape 段由 ndim 的 uint64 和每个维度的 uint64 构成，全部采用大端。
    不转换字节序、不规范化 NaN、不折叠正负零，也不转换数值精度。
    """
    values = _arrays(arrays, copy=False)
    digest = hashlib.sha256(FORMAT.encode('ascii') + b'\x00')
    digest.update(struct.pack('>Q', len(values)))
    for name in sorted(values):
        array = values[name]
        shape = struct.pack('>Q', array.ndim)
        shape += b''.join(struct.pack('>Q', int(size)) for size in array.shape)
        for part in (name.encode('utf-8'), array.dtype.str.encode('ascii'), shape):
            digest.update(struct.pack('>Q', len(part)))
            digest.update(part)
        digest.update(struct.pack('>Q', array.nbytes))
        if array.nbytes:
            # 连续数组通过 buffer 摘要，避免为大特征再复制一份 bytes；空数组
            # 不 cast memoryview，兼容 (0, 7) 等含零维度的形状。
            digest.update(memoryview(array).cast('B') if array.flags.c_contiguous
                          else array.tobytes(order='C'))
    return digest.hexdigest()


def _identity(path: str) -> tuple[int, int, int, int, int]:
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise FeatureFileChangedError(f'特征文件不存在或无法 stat: {path}') from exc
    if (not stat.S_ISREG(info.st_mode)
            or getattr(info, 'st_file_attributes', 0)
            & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)):
        raise FeatureFileChangedError('特征文件必须是普通文件，不能是符号链接/重解析点')
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _text_attr(obj: Any, name: str) -> str:
    h5 = _hdf5()
    if name not in obj.attrs:
        raise FeatureStoreError(f'缺少属性 {name}')
    with closing(obj.attrs.get_id(name)) as attr:
        with closing(attr.get_type()) as kind:
            if attr.shape != () or kind.get_class() != h5.h5t.STRING:
                raise FeatureStoreError(f'属性 {name} 必须是标量字符串')
    value = obj.attrs[name]
    if isinstance(value, bytes):
        try:
            value = value.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise FeatureStoreError(f'属性 {name} 不是 UTF-8') from exc
    if not isinstance(value, str):
        raise FeatureStoreError(f'属性 {name} 必须是字符串')
    return value


def _int_attr(obj: Any, name: str) -> int:
    if name not in obj.attrs:
        raise FeatureStoreError(f'缺少属性 {name}')
    with closing(obj.attrs.get_id(name)) as attr:
        if attr.shape != ():
            raise FeatureStoreError(f'属性 {name} 必须是整数标量')
        _dtype(attr.dtype)
        if attr.dtype.kind not in ('i', 'u'):
            raise FeatureStoreError(f'属性 {name} 必须是非负整数')
        with closing(attr.get_type()) as actual, closing(_hdf5().h5t.py_create(attr.dtype)) as expected:
            if not actual.equal(expected):
                raise FeatureStoreError(f'属性 {name} 具有非常规 HDF5 整数类型')
    value = int(obj.attrs[name])
    if value < 0:
        raise FeatureStoreError(f'属性 {name} 必须是非负整数')
    return value


def _hard_object(group: Any, name: str, expected: type):
    # 必须先询问链接类型，不能先 group[name]，否则外链会自动打开外部文件。
    link = group.get(name, getlink=True)
    if link is None:
        raise FeatureStoreError(f'缺少 HDF5 对象 {group.name}/{name}')
    if not isinstance(link, _hdf5().HardLink):
        raise FeatureStoreError(f'禁止 HDF5 soft/external link: {group.name}/{name}')
    obj = group[name]
    if not isinstance(obj, expected):
        raise FeatureStoreError(f'HDF5 对象类型错误: {group.name}/{name}')
    return obj


def _root(file: Any, *, require_complete: bool) -> dict[str, Any]:
    h5 = _hdf5()
    if _text_attr(file, 'format') != FORMAT:
        raise FeatureStoreError('HDF5 root format 不匹配')
    if 'complete' not in file.attrs:
        raise FeatureStoreError('HDF5 root 缺少 complete')
    with closing(file.attrs.get_id('complete')) as attr:
        with closing(attr.get_type()) as actual, closing(h5.h5t.py_create(np.dtype('bool'), logical=True)) as expected:
            if attr.shape != () or not actual.equal(expected):
                raise FeatureStoreError('HDF5 root complete 必须是标准 bool 标量')
    complete = bool(file.attrs['complete'])
    if require_complete and not complete:
        raise FeatureStoreError('HDF5 root complete=false；文件尚未 finalize')
    count = _int_attr(file, 'count')
    if set(file.keys()) != {'records', '_pending'}:
        raise FeatureStoreError('HDF5 root 只允许 records 和 _pending')
    records = _hard_object(file, 'records', h5.Group)
    pending = _hard_object(file, '_pending', h5.Group)
    if len(pending):
        raise FeatureStoreError('HDF5 中存在未提交的临时事务')
    if len(records) != count:
        raise FeatureStoreError('HDF5 root count 与 records 数量不一致')
    # 每次打开句柄只扫一次索引，禁止通过一条正常记录掩盖其余索引中的外链。
    # 不读取数值，也不在 metadata 热路径逐记录调用 Path.resolve。
    for key in records:
        _key(key)
        _hard_object(records, key, h5.Group)
    return {'format': FORMAT, 'complete': complete, 'count': count}


def _declared_waveform_deflate(file: Any, *, allowed: bool) -> int:
    if _WAVEFORM_DEFLATE_ATTR not in file.attrs:
        return 0
    level = _int_attr(file, _WAVEFORM_DEFLATE_ATTR)
    if not allowed or level not in WAVEFORM_DEFLATE_LEVELS:
        raise FeatureStoreError('只有 ACO 嵌入区段允许声明指定级别的波形压缩')
    return level


def _dataset(dataset: Any, *, waveform_deflate: int = 0) -> None:
    h5 = _hdf5()
    _dtype(dataset.dtype)
    if dataset.shape is None:
        raise FeatureStoreError('禁止 HDF5 NULL dataspace')
    with closing(dataset.id.get_type()) as actual, closing(h5.h5t.py_create(dataset.dtype, logical=True)) as expected:
        # NumPy dtype 本身不足以识别 HDF5 bitfield、缩窄 precision 的整数和
        # 自定义浮点。比较底层类型，只有标准 bool/complex 映射才予以接受。
        if not actual.equal(expected):
            raise FeatureStoreError('禁止非常规 HDF5 数值类型')
    with closing(dataset.id.get_create_plist()) as options:
        if waveform_deflate:
            # 只接受写入器定义的定长 Float32 波形布局。核对底层滤镜及顺序，
            # 避免相同的高级属性掩盖额外滤镜、外部数据或非标准布局。
            valid_shape = (dataset.ndim == 1 and dataset.shape[0] > 0
                           and dataset.dtype == np.dtype('float32') and dataset.maxshape == dataset.shape)
            if (not valid_shape or options.get_external_count() or options.get_layout() != h5.h5d.CHUNKED
                    or options.get_nfilters() != 2
                    or options.get_chunk() != (min(WAVEFORM_CHUNK_SAMPLES, dataset.shape[0]),)):
                raise FeatureStoreError('ACO Float32 波形的压缩数据集布局不符')
            shuffle, deflate = (options.get_filter(index) for index in range(2))
            if ((shuffle[0], shuffle[2]) != (h5.h5z.FILTER_SHUFFLE, (dataset.dtype.itemsize,))
                    or (deflate[0], deflate[2]) != (h5.h5z.FILTER_DEFLATE, (waveform_deflate,))):
                raise FeatureStoreError('ACO 波形仅允许声明级别的 shuffle → deflate 滤镜')
        elif (options.get_nfilters() or options.get_external_count()
              or options.get_layout() != h5.h5d.CONTIGUOUS):
            raise FeatureStoreError('字段必须是无压缩、无外部存储的连续 HDF5 Dataset')


def _record(group: Any, key: str, *, uid: str | None,
            checksum: str | None = None, waveform_deflate: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    stored_uid = _text_attr(group, 'uid')
    if _uid_key(stored_uid) != key or (uid is not None and stored_uid != uid):
        raise FeatureStoreError('记录 UID 与 index/传入 uid 不一致')
    sha256 = _text_attr(group, 'sha256')
    if _HEX.fullmatch(sha256) is None:
        raise FeatureStoreError('记录 sha256 属性不是规范摘要')
    if checksum is not None and sha256 != _key(checksum):
        raise FeatureStoreError('记录 sha256 与传入 checksum 不一致')
    byte_count = _int_attr(group, 'bytes')
    fields = {}
    actual_bytes = 0
    for name in sorted(group.keys()):
        _field(name)
        dataset = _hard_object(group, name, _hdf5().Dataset)
        _dataset(dataset, waveform_deflate=waveform_deflate if name == 'waveform' else 0)
        actual_bytes += math.prod(dataset.shape) * dataset.dtype.itemsize
        fields[name] = dataset
    if byte_count != actual_bytes:
        raise FeatureStoreError('记录 bytes 与完整字段形状不一致')
    return {'index': key, 'sha256': sha256, 'bytes': byte_count}, fields


def _read_record(group: Any, key: str, *, uid: str | None,
                 checksum: str | None = None, waveform_deflate: int = 0) -> dict[str, np.ndarray]:
    metadata, fields = _record(group, key, uid=uid, checksum=checksum, waveform_deflate=waveform_deflate)
    values = {}
    for name, dataset in fields.items():
        # 预分配原 dtype，避免 dataset[()] 返回 NumPy 标量后丢失大端 dtype。
        # 空数组没有可读取的数据；显式跳过也避开 HDF5 对零维度选择的限制。
        array = np.empty(dataset.shape, dtype=dataset.dtype, order='C')
        if array.size:
            dataset.read_direct(array)
        values[name] = array
    if feature_digest(values) != metadata['sha256']:
        raise FeatureStoreError('记录数值 SHA256 校验失败')
    return values


class IndexedFeatureWriter:
    """独占新建的单进程写入器；同一实例的线程由 RLock 串行提交。

    正常退出 with 会 finalize；异常退出或 close 仅关闭，保持 complete=false。
    add 返回前完成读回摘要、group move、count 更新和 flush，writer.read 可立即读。
    """

    def __init__(self, path: str | os.PathLike[str], *, append_at: int | None = None,
                 waveform_deflate: int = 0, append_limit: int | None = None):
        if (type(waveform_deflate) is not int or waveform_deflate not in (0, *WAVEFORM_DEFLATE_LEVELS)
                or (append_at is None and (waveform_deflate or append_limit is not None))):
            raise FeatureStoreError('波形压缩和追加限制仅适用于追加的 ACO 区段')
        self._waveform_deflate = waveform_deflate
        self.path = os.path.abspath(os.fspath(path))
        self._lock = threading.RLock()
        self._pid = os.getpid()
        self._file = None
        self._finalized = False
        self._count = 0
        self._region_file = None
        try:
            if append_at is None:
                self._file = _hdf5().File(self.path, 'x')
            else:
                from utils.shared_features import Hdf5Region

                _identity(self.path)
                self._region_file = Hdf5Region(self.path, append_at, write_limit=append_limit)
                self._file = _hdf5().File(self._region_file, 'w')
            self._file.attrs['format'] = FORMAT
            self._file.attrs['complete'] = np.bool_(False)
            self._file.attrs['count'] = np.uint64(0)
            if self._waveform_deflate:
                self._file.attrs[_WAVEFORM_DEFLATE_ATTR] = np.uint64(self._waveform_deflate)
            self._file.create_group('records')
            self._file.create_group('_pending')
            self._flush(self._file)
            self._identity = _identity(self.path)
        except BaseException:
            self.close()
            raise

    def _flush(self, file):
        file.flush()
        if self._region_file is not None:
            self._region_file.require_write_success()

    def _open(self):
        if os.getpid() != self._pid:
            raise RuntimeError('HDF5 writer 不能跨进程共享')
        if self._file is None:
            raise ValueError('HDF5 writer 已关闭')
        if _identity(self.path) != self._identity:
            raise FeatureFileChangedError('写入器特征文件身份/stat 已变化')
        return self._file

    def add(self, key: str, arrays: Mapping[str, np.ndarray], *, uid: str) -> dict[str, Any]:
        with self._lock:
            file = self._open()
            _key(key)
            if _uid_key(uid) != key:
                raise FeatureStoreError('index 必须等于 UTF-8 uid 的 SHA256')
            records = file['records']
            if records.get(key, getlink=True) is not None:
                raise FeatureStoreError(f'重复 index，禁止覆盖: {key}')
            values = _arrays(arrays, copy=True)
            metadata = {'index': key, 'sha256': feature_digest(values),
                        'bytes': sum(value.nbytes for value in values.values())}
            transaction = uuid.uuid4().hex
            pending = file['_pending']
            previous_count = self._count
            try:
                group = pending.create_group(transaction)
                group.attrs['uid'] = uid
                group.attrs['sha256'] = metadata['sha256']
                group.attrs['bytes'] = np.uint64(metadata['bytes'])
                for name, array in values.items():
                    layout = {'chunks': None, 'compression': None}
                    if name == 'waveform' and self._waveform_deflate:
                        if array.ndim != 1 or not array.size or array.dtype != np.dtype('float32'):
                            raise FeatureStoreError('只允许压缩非空一维 Float32 波形')
                        layout = {'chunks': (min(WAVEFORM_CHUNK_SAMPLES, array.size),), 'compression': 'gzip',
                                  'shuffle': True, 'compression_opts': self._waveform_deflate}
                    group.create_dataset(name, data=array, dtype=array.dtype, shape=array.shape, **layout)
                self._flush(file)
                _read_record(group, key, uid=uid, checksum=metadata['sha256'],
                             waveform_deflate=self._waveform_deflate)
                file.move(f'_pending/{transaction}', f'records/{key}')
                # 使用已提交计数做增量更新。HDF5 旧式
                # symbol table 的 len(group) 会遍历索引，不能每写一条重数全库。
                file.attrs.modify('count', np.uint64(previous_count + 1))
                self._flush(file)
                self._identity = _identity(self.path)
                self._count = previous_count + 1
                return metadata
            except BaseException:
                if self._region_file is not None and self._region_file.write_failure is not None:
                    error = self._region_file.write_failure
                    self.close()
                    raise error
                # 包括 KeyboardInterrupt：失败事务不留在 records。若连回滚都
                # 失败，立即关闭，禁止调用方把这个 writer 继续当成功状态使用。
                try:
                    # 根据实际链接回滚，不能依赖 move 后再设置的 Python 标记：
                    # 信号或异常可能恰好落在 move 成功与标记赋值之间。
                    if records.get(key, getlink=True) is not None:
                        del records[key]
                    if transaction in pending:
                        del pending[transaction]
                    file.attrs.modify('count', np.uint64(previous_count))
                    self._flush(file)
                    self._identity = _identity(self.path)
                    self._count = previous_count
                except BaseException:
                    self.close()
                    raise
                raise

    def read(self, key: str, *, uid: str | None = None,
             checksum: str | None = None) -> dict[str, np.ndarray]:
        with self._lock:
            file = self._open()
            group = _hard_object(file['records'], _key(key), _hdf5().Group)
            return _read_record(group, key, uid=uid, checksum=checksum,
                                waveform_deflate=self._waveform_deflate)

    def set_text_attribute(self, name: str, value: str) -> None:
        """写入调用方的封口元信息，保留索引的三个根属性。"""
        with self._lock:
            file = self._open()
            if name in file.attrs or not isinstance(value, str):
                raise FeatureStoreError('附加属性须为新的文本属性')
            file.attrs[name] = value
            self._flush(file)
            self._identity = _identity(self.path)

    def finalize(self) -> None:
        with self._lock:
            if self._finalized:
                return
            file = self._open()
            try:
                header = _root(file, require_complete=False)
                if header['count'] != self._count:
                    raise FeatureStoreError('封口时增量计数与实际完整索引不一致')
                file.attrs.modify('complete', np.bool_(True))
                self._flush(file)
                self._finalized = True
            except BaseException:
                if self._region_file is None or self._region_file.write_failure is None:
                    file.attrs.modify('complete', np.bool_(False))
                    self._flush(file)
                raise
            finally:
                region = self._region_file
                self.close()
                # 底层文件关闭也可能触发最后的 HDF5 写入，发布前必须查其状态。
                if region is not None:
                    region.require_write_success()

    def close(self) -> None:
        with self._lock:
            file, self._file = self._file, None
            source, self._region_file = self._region_file, None
            try:
                if file is not None:
                    file.close()
            finally:
                if source is not None:
                    source.close()

    def __enter__(self):
        with self._lock:
            self._open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.finalize()
        else:
            self.close()
        return False

    def __getstate__(self):
        raise TypeError('HDF5 writer 不可 pickle；请只在拥有它的进程写入')

    def __del__(self):
        if getattr(self, '_pid', None) == os.getpid():
            self.close()


class IndexedFeatureReader:
    """固定文件快照的延迟只读读取器，允许多个 worker 各自打开只读句柄。

    构造时仅保存普通文件的 stat；首次 len/header/describe/read 才打开 HDF5 并
    验证 root。每次公开读取前后都比较 stat/文件身份，变化即明确失败。
    describe 只读取元数据；read 始终读取全部字段并计算 SHA256。
    """

    def __init__(self, path: str | os.PathLike[str], *, require_complete: bool = True,
                 region: tuple[int, int] | None = None, allow_waveform_deflate: bool = False):
        if type(allow_waveform_deflate) is not bool or (allow_waveform_deflate and region is None):
            raise FeatureStoreError('只有 ACO 嵌入区段可选择读取压缩波形')
        self._allow_waveform_deflate = allow_waveform_deflate
        self._waveform_deflate = 0
        if not isinstance(require_complete, bool):
            raise TypeError('require_complete 必须是 bool')
        self.path = os.path.abspath(os.fspath(path))
        self.require_complete = require_complete
        self._region = region
        self._region_file = None
        self._identity = _identity(self.path)
        self._file = None
        self._header = None
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self._closed = False

    def _process_lock(self):
        if self._pid != os.getpid():
            # spawn 由 __getstate__ 去除句柄；此分支同时防止 fork 后沿用父进程
            # 的 Python 锁或 HDF5 句柄。每个 PID 必须重新打开并重验 root。
            self._dispose_file()
            self._header = None
            self._lock = threading.RLock()
            self._pid = os.getpid()
        return self._lock

    def _check_identity(self) -> None:
        if _identity(self.path) != self._identity:
            raise FeatureFileChangedError('特征文件身份/stat 已变化，请重新创建 reader')

    def _open(self):
        if self._closed:
            raise ValueError('HDF5 reader 已关闭')
        self._check_identity()
        if self._file is None:
            try:
                if self._region is None:
                    self._file = _hdf5().File(self.path, 'r')
                else:
                    from utils.shared_features import Hdf5Region

                    offset, length = self._region
                    self._region_file = Hdf5Region(self.path, offset, length=length)
                    self._file = _hdf5().File(self._region_file, 'r')
                self._check_identity()
                self._header = _root(self._file, require_complete=self.require_complete)
                self._waveform_deflate = _declared_waveform_deflate(self._file, allowed=self._allow_waveform_deflate)
                self._check_identity()
            except BaseException:
                self._dispose_file()
                raise
        return self._file

    def _dispose_file(self):
        # HDF5 必须先关闭，才能释放它仍可能调用的区域句柄。
        file, self._file = self._file, None
        source, self._region_file = self._region_file, None
        try:
            if file is not None:
                file.close()
        finally:
            if source is not None:
                source.close()

    def text_attribute(self, name: str) -> str:
        with self._process_lock():
            result = _text_attr(self._open(), name)
            self._check_identity()
            return result

    @property
    def header(self) -> dict[str, Any]:
        """返回经过验证的 format/complete/count 副本，不暴露可变内部元数据。"""
        with self._process_lock():
            self._open()
            result = dict(self._header)
            self._check_identity()
            return result

    @property
    def waveform_deflate(self) -> int:
        with self._process_lock():
            self._open()
            return self._waveform_deflate

    @property
    def metadata(self) -> dict[str, Any]:
        """header 的等价只读入口，方便 prepare/training 取得轻量文件信息。"""
        return self.header

    def __len__(self) -> int:
        return self.header['count']

    def describe(self, key: str, *, uid: str | None = None) -> dict[str, Any]:
        with self._process_lock():
            file = self._open()
            group = _hard_object(file['records'], _key(key), _hdf5().Group)
            result, _ = _record(group, key, uid=uid, waveform_deflate=self._waveform_deflate)
            self._check_identity()
            return result

    def read(self, key: str, *, uid: str | None = None,
             checksum: str | None = None) -> dict[str, np.ndarray]:
        with self._process_lock():
            file = self._open()
            group = _hard_object(file['records'], _key(key), _hdf5().Group)
            result = _read_record(group, key, uid=uid, checksum=checksum, waveform_deflate=self._waveform_deflate)
            self._check_identity()
            return result

    def close(self) -> None:
        with self._process_lock():
            self._closed = True
            self._header = None
            self._dispose_file()

    def __getstate__(self):
        with self._process_lock():
            # 序列化配置与身份快照，不序列化 HDF5 对象、线程锁或进程句柄。
            state = dict(self.__dict__)
            state.update(_file=None, _header=None, _pid=None, _region_file=None)
            state.pop('_lock')
            return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._file = None
        self._region_file = None
        self._header = None
        self._pid = os.getpid()
        self._lock = threading.RLock()

    def __enter__(self):
        with self._process_lock():
            if self._closed:
                raise ValueError('HDF5 reader 已关闭')
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def __del__(self):
        if hasattr(self, '_lock'):
            self.close()
