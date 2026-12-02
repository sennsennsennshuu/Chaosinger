"""为 features.data 追加独立的 Acoustic 载荷，保留原 HDF5 特征的字节身份。"""
from __future__ import annotations

import errno
import hashlib
import io
import os
from pathlib import Path
import struct


# 原特征、完整教师 HDF5、固定尾标按顺序存放。尾标不属于任一 HDF5 的地址范围。
_MAGIC = b'CHAOSINGER-ACO1!'
_FOOTER = struct.Struct('<16sQQ')
ACOUSTIC_FOOTER_BYTES = _FOOTER.size
_BLOCK_SIZE = 4 * 1024 * 1024


def _layout(handle):
    total = handle.seek(0, os.SEEK_END)
    if total >= _FOOTER.size:
        handle.seek(-_FOOTER.size, os.SEEK_END)
        magic, offset, length = _FOOTER.unpack(handle.read(_FOOTER.size))
        if magic == _MAGIC:
            if not offset or not length or offset + length + _FOOTER.size != total:
                raise ValueError('features.data 中的 Acoustic 载荷范围损坏')
            return offset, (offset, length)
    return total, None


def feature_layout(path):
    """返回基础字节数，以及已封口的 Acoustic 载荷范围（若存在）。"""
    from utils.indexed_datasets import _identity

    identity = _identity(path)
    with Path(path).open('rb') as handle:
        result = _layout(handle)
    if _identity(path) != identity:
        raise ValueError('读取 features.data 尾标期间文件已变化')
    return result


def base_feature_identity(path, *, copy_to=None):
    """只对原特征区间计算 SHA；可在同一次顺序读取中写出待发布的副本。"""
    from utils.indexed_datasets import _identity

    identity = _identity(path)
    with Path(path).open('rb') as source:
        length, _ = _layout(source)
        source.seek(0)
        digest = hashlib.sha256()
        remaining = length
        while remaining:
            block = source.read(min(remaining, _BLOCK_SIZE))
            if not block:
                raise ValueError('计算原特征摘要期间文件提前结束')
            digest.update(block)
            if copy_to is not None:
                copy_to.write(block)
            remaining -= len(block)
    if _identity(path) != identity:
        raise ValueError('计算原特征摘要期间文件已变化')
    return {'sha256': digest.hexdigest(), 'bytes': length}


def reflink_feature_base(path, destination):
    """同盘克隆后截去旧 ACO 载荷，只保留与原文件共享的基础区段。"""
    from utils.indexed_datasets import _identity

    try:
        from fcntl import FICLONE, ioctl
    except ImportError as error:
        raise OSError('--reflink 需要支持 FICLONE 的 Linux 环境') from error
    original = _identity(path)
    with Path(path).open('rb') as source, Path(destination).open('xb') as target:
        length, _ = _layout(source)
        try:
            # 显式启用时必须由文件系统确认共享区块。失败交给暂存事务清理。
            ioctl(target.fileno(), FICLONE, source.fileno())
        except OSError as error:
            raise OSError(error.errno, f'--reflink 无法克隆同盘基础特征：{error.strerror}') from error
        target.truncate(length)
    if _identity(path) != original:
        raise ValueError('克隆基础特征期间原文件已变化')
    return base_feature_identity(destination)


def seal_acoustic_region(path, offset, *, max_append_bytes=None):
    """仅对已关闭的暂存文件写尾标；调用端在发布前重新打开并检验全部记录。"""
    with Path(path).open('r+b') as handle:
        length = handle.seek(0, os.SEEK_END) - offset
        if offset <= 0 or length <= 0:
            raise ValueError('不可封口空的基础特征或 Acoustic 载荷')
        if max_append_bytes is not None and length + ACOUSTIC_FOOTER_BYTES > max_append_bytes:
            raise OSError(errno.ENOSPC, 'ACO 追加区段和尾标超过字节上限')
        handle.write(_FOOTER.pack(_MAGIC, offset, length))
        handle.flush()


class Hdf5Region(io.RawIOBase):
    """给 HDF5 一个定位到载荷起点的文件视图，不把载荷复制到内存或其它文件。"""

    def __init__(self, path, offset, *, length=None, write_limit=None):
        super().__init__()
        self.offset = offset
        self.length = length
        self.write_limit = write_limit
        self.write_failure = None
        self._discard_size = 0
        self.handle = None
        if type(offset) is not int or offset <= 0 or (length is not None and (
                type(length) is not int or length <= 0)):
            raise ValueError('HDF5 载荷范围必须为正整数字节')
        if write_limit is not None and (length is not None or type(write_limit) is not int or write_limit <= 0):
            raise ValueError('HDF5 写入上限须是可写追加区段的正整数字节')
        self.handle = Path(path).open('rb' if length is not None else 'r+b', buffering=0)
        try:
            total = self.handle.seek(0, os.SEEK_END)
            if (length is None and offset != total) or (length is not None and offset + length > total):
                raise ValueError('HDF5 载荷与文件长度不符')
            self.seek(0)
        except BaseException:
            self.close()
            raise

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_CUR:
            offset += self.tell()
        elif whence == os.SEEK_END:
            if self.length is not None:
                offset += self.length
            elif self.write_failure is not None:
                offset += self._discard_size
            else:
                offset += os.fstat(self.handle.fileno()).st_size - self.offset
        elif whence != os.SEEK_SET:
            raise ValueError('未知的 HDF5 seek 模式')
        if offset < 0:
            raise ValueError('HDF5 不能访问载荷起点之前的基础特征')
        return self.handle.seek(self.offset + offset) - self.offset

    def tell(self):
        return self.handle.tell() - self.offset

    def readinto(self, value):
        view = memoryview(value).cast('B')
        if self.length is not None:
            view = view[:max(0, self.length - self.tell())]
        return self.handle.readinto(view)

    def _discard_writes(self, error):
        self._discard_size = os.fstat(self.handle.fileno()).st_size - self.offset
        self.write_failure = error

    def _reject_write(self, end):
        if self.write_failure is None and self.write_limit is not None and end > self.write_limit:
            self._discard_writes(OSError(errno.ENOSPC, 'ACO HDF5 写入将超过追加字节上限'))
        return self.write_failure is not None

    def require_write_success(self):
        if self.write_failure is not None:
            raise self.write_failure

    def write(self, value):
        size = memoryview(value).nbytes
        end = self.tell() + size
        if not self._reject_write(end):
            try:
                written = self.handle.write(value)
                if written != size:
                    self._discard_writes(OSError(errno.ENOSPC, f'ACO 暂存写入不完整：{written}/{size} B'))
                else:
                    return written
            except OSError as error:
                self._discard_writes(error)
        # h5py fileobj 回调抛容量异常后会在析构中反复 flush，实测可触发原生崩溃。
        # 此时永久废弃暂存文件，只推进虚拟位置供 HDF5 退出。调用方每次 flush
        # 后立即报告原错误，已废弃文件不会进入读回、封口或发布。
        self.seek(end)
        self._discard_size = max(self._discard_size, end)
        return size

    def truncate(self, size=None):
        size = self.tell() if size is None else size
        if size < 0:
            raise ValueError('HDF5 不能截断载荷起点之前的基础特征')
        if not self._reject_write(size):
            try:
                return self.handle.truncate(self.offset + size) - self.offset
            except OSError as error:
                self._discard_writes(error)
        self._discard_size = size
        return size

    def flush(self):
        if self.handle is not None and self.write_failure is None:
            try:
                self.handle.flush()
            except OSError as error:
                if self.length is not None:
                    raise
                self._discard_writes(error)

    def close(self):
        try:
            super().close()
        finally:
            if self.handle is not None:
                self.handle.close()
