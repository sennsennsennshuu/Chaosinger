"""准备阶段的旁路缓存：收据是提交点，失败与损坏只能退回重新计算。

调用方把 ``root`` 固定为 ``output.parent / '.private' / 'feature_cache'``，
不要传入本轮 stage。context 包含整版配置，key 包含原音频、记录、切片、
表、配置、源码、RMVPE 权重与设备等指纹；本模块不猜测或补造这些身份。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import shutil
from typing import Any
from uuid import uuid4

import numpy as np

from training.data import validate_feature_arrays


def _canonical_json(value: Any) -> bytes:
    """只接受真正的 JSON 值，避免字符串化对象或非字符串键造成身份碰撞。"""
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


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """重复字段不能由 JSON 解析器静默覆盖，否则收据含义不唯一。"""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('缓存收据包含重复字段')
        result[key] = value
    return result


def _sha256_file(handle: Any) -> str:
    """分块校验同一已打开文件，避免为整个 NPZ 额外分配一份内存。"""
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


class FeatureCache:
    """按整版 context 和逐条 key 隔离的安全特征缓存。

    ``load(key)`` 返回 ``(arrays, item)`` 或 ``None``；任何读取、身份、
    SHA 或特征校验错误均计为 miss。``save`` 失败会抛出原异常，让主线
    决定记录警告还是停止；已经提交的其他条目和旧版本目录不受影响。
    """

    def __init__(self, root: Path, context: dict):
        if not isinstance(context, dict):
            raise ValueError('缓存 context 必须是字典')
        # 立刻拍下快照，之后调用方修改原配置也不能改变本实例的版本身份。
        snapshot = json.loads(_canonical_json(context))
        self._num_mels = snapshot.get('num_mels')
        if type(self._num_mels) is not int or self._num_mels < 1:
            raise ValueError('缓存 context.num_mels 必须是正整数')
        self.root = Path(root).resolve()
        self.context_sha256 = hashlib.sha256(_canonical_json(
            {'schema_version': 1, 'context': snapshot})).hexdigest()
        self.hits = 0
        self.misses = 0
        # 固定根只解析一次。逐文件反复resolve会触发Windows对不存在文件的
        # 多级链接回溯，在exFAT大量小文件场景中比实际提取计算还慢。
        self._root_identity = None
        self._namespace_identity = None
        # exFAT平铺数万文件时，逐次文件查询需要扫描很长目录链。
        # 以key前两位分成256个桶；保留每桶的身份与重解析点检查。
        self._bucket_identities = {}
        self._anchor = self.root
        while not self._anchor.exists():
            self._anchor = self._anchor.parent
        self._anchor_identity = self._directory_identity(self._anchor)

    @staticmethod
    def _directory_identity(path: Path):
        """用一次lstat核目录身份并拒绝所有重解析点，不跟随junction/symlink。"""
        info = path.lstat()
        reparse = getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
        if not stat.S_ISDIR(info.st_mode) or reparse:
            raise ValueError('缓存目录不是普通目录或含链接重定向')
        return info.st_dev, info.st_ino

    def _check_directories(self):
        """固定根/版本目录每次验证身份，根外路径和目录替换不能绕过检查。

        对根尚不存在的只读miss不创建目录；第一次写入前核已存在祖先，
        根创建后固定其设备/文件ID。目录句柄竞争边界与原路径API一致，
        不把“减少重复resolve”误当成可以取消重解析点与身份检查。
        """
        if self._root_identity is None:
            if self._directory_identity(self._anchor) != self._anchor_identity:
                raise ValueError('缓存根祖先目录身份已变化')
            # 尚未创建的中间层也可能被其他进程换成junction；在首次mkdir
            # 前逐层拒绝重解析点。根固定后无需对每个文件重复遍历全部祖先。
            current = self._anchor
            for part in self.root.relative_to(self._anchor).parts:
                current = current / part
                try:
                    self._directory_identity(current)
                except FileNotFoundError:
                    break
        try:
            identity = self._directory_identity(self.root)
        except FileNotFoundError:
            if self._root_identity is not None:
                raise ValueError('缓存根目录已被移除')
            return
        if self._root_identity is None:
            self._root_identity = identity
        elif identity != self._root_identity:
            raise ValueError('缓存根目录身份已变化')
        directory = self.root / self.context_sha256
        try:
            identity = self._directory_identity(directory)
        except FileNotFoundError:
            if self._namespace_identity is not None:
                raise ValueError('缓存版本目录已被移除')
            return
        if self._namespace_identity is None:
            self._namespace_identity = identity
        elif identity != self._namespace_identity:
            raise ValueError('缓存版本目录身份已变化')

    def _path(self, name: str) -> Path:
        """所有磁盘路径由哈希生成，并在打开、替换及清理前检查真实根。"""
        if (not name or Path(name).name != name or '/' in name or '\\' in name
                or ':' in name or name in ('.', '..')):
            raise ValueError('缓存路径离开固定根或经过重定向链接')
        if re.match(r'^[0-9a-f]{64}\.', name) is None:
            raise ValueError('缓存文件名必须以前64位key哈希开头')
        prefix = name[:2]
        directory = self.root / self.context_sha256 / prefix
        path = directory / name
        self._check_directories()
        try:
            identity = self._directory_identity(directory)
        except FileNotFoundError:
            if prefix in self._bucket_identities:
                raise ValueError('缓存分桶目录已被移除')
        else:
            previous = self._bucket_identities.setdefault(prefix, identity)
            if previous != identity:
                raise ValueError('缓存分桶目录身份已变化')
        try:
            info = path.lstat()
        except FileNotFoundError:
            pass
        else:
            if (stat.S_ISLNK(info.st_mode)
                    or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
                raise ValueError('缓存文件不能是链接或重解析点')
        return path

    @staticmethod
    def _key_hash(key: dict) -> str:
        if not isinstance(key, dict):
            raise ValueError('缓存 key 必须是字典')
        return hashlib.sha256(_canonical_json(key)).hexdigest()

    def _receipt(self, key_hash: str) -> dict:
        receipt = json.loads(self._path(f'{key_hash}.json').read_text(encoding='utf-8'),
                             object_pairs_hook=_unique_object)
        if not isinstance(receipt, dict):
            raise ValueError('缓存收据必须是字典')
        checksum = receipt.pop('receipt_sha256')
        if checksum != hashlib.sha256(_canonical_json(receipt)).hexdigest():
            raise ValueError('缓存收据 SHA 不匹配')
        if (set(receipt) != {'schema_version', 'context_sha256', 'key_sha256',
                             'npz', 'npz_sha256', 'item'}
                or type(receipt['schema_version']) is not int or receipt['schema_version'] != 1
                or receipt['context_sha256'] != self.context_sha256
                or receipt['key_sha256'] != key_hash
                or not isinstance(receipt['npz'], str)
                or re.fullmatch(re.escape(key_hash) + r'\.[0-9a-f]{32}\.npz', receipt['npz']) is None
                or not isinstance(receipt['npz_sha256'], str)
                or re.fullmatch(r'[0-9a-f]{64}', receipt['npz_sha256']) is None
                or not isinstance(receipt['item'], dict)):
            raise ValueError('缓存收据身份或路径无效')
        self._path(receipt['npz'])
        return receipt

    def _read_arrays(self, path: Path, checksum: str, item: dict) -> dict[str, np.ndarray]:
        with path.open('rb') as handle:
            if _sha256_file(handle) != checksum:
                raise ValueError('缓存 NPZ SHA 不匹配')
            handle.seek(0)
            with np.load(handle, allow_pickle=False) as archive:
                if len(archive.files) != len(set(archive.files)):
                    raise ValueError('缓存 NPZ 包含重复数组名')
                arrays = {name: archive[name] for name in archive.files}
        # 收据中的帧数不能缺省为 None，从而绕过 manifest 与数组的一致性。
        if type(item['num_frames']) is not int or item['num_frames'] < 1:
            raise ValueError('缓存条目 num_frames 必须是正整数')
        validate_feature_arrays(arrays, expected_frames=item['num_frames'],
                                expected_mels=self._num_mels)
        return arrays

    def load(self, key: dict) -> tuple[dict[str, np.ndarray], dict] | None:
        """只认已提交且完整验证的条目；不修补数组、不创建目录。"""
        try:
            receipt = self._receipt(self._key_hash(key))
            arrays = self._read_arrays(self._path(receipt['npz']),
                                       receipt['npz_sha256'], receipt['item'])
        except Exception:
            # 缓存是可丢弃的加速层；IO、JSON、ZIP、NumPy 和校验错误统一回退。
            # 不捕获 KeyboardInterrupt/SystemExit，保留正常的用户中断语义。
            self.misses += 1
            return None
        self.hits += 1
        return arrays, receipt['item']

    def save(self, key: dict, arrays: dict[str, np.ndarray], item: dict) -> None:
        """先落盘并读回 NPZ，再原子提交收据；失败只清理本次创建的小文件。"""
        key_hash = self._key_hash(key)
        if not isinstance(item, dict):
            raise ValueError('缓存 item 必须是字典')
        item = json.loads(_canonical_json(item))
        if type(item.get('num_frames')) is not int or item['num_frames'] < 1:
            raise ValueError('缓存条目 num_frames 必须是正整数')
        validate_feature_arrays(arrays, expected_frames=item['num_frames'], expected_mels=self._num_mels)
        receipt_path = self._path(f'{key_hash}.json')
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        # 重新检查 mkdir 后的目录；不允许已有符号链接把写入导向其他版本或外部。
        self._path(receipt_path.name)
        previous = None
        try:
            previous = self._receipt(key_hash)['npz']
        except Exception:
            pass
        token = uuid4().hex
        blob_name = f'{key_hash}.{token}.npz'
        temporary_name = f'{blob_name}.tmp'
        receipt_temporary_name = f'{key_hash}.{token}.json.tmp'
        published = False
        try:
            with self._path(temporary_name).open('xb') as handle:
                np.savez_compressed(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            with self._path(temporary_name).open('rb') as handle:
                checksum = _sha256_file(handle)
            self._read_arrays(self._path(temporary_name), checksum, item)
            os.replace(self._path(temporary_name), self._path(blob_name))
            receipt = {'schema_version': 1, 'context_sha256': self.context_sha256,
                       'key_sha256': key_hash, 'npz': blob_name, 'npz_sha256': checksum, 'item': item}
            receipt['receipt_sha256'] = hashlib.sha256(_canonical_json(receipt)).hexdigest()
            with self._path(receipt_temporary_name).open('xb') as handle:
                handle.write(_canonical_json(receipt))
                handle.flush()
                os.fsync(handle.fileno())
            # 唯一提交点：读者永远不会看到半份 JSON，也不会认领未提交的 NPZ。
            os.replace(self._path(receipt_temporary_name), self._path(receipt_path.name))
            published = True
        finally:
            names = [temporary_name, receipt_temporary_name]
            if not published:
                names.append(blob_name)
            elif previous is not None:
                # 新收据确认提交后，仅回收同一 key 的旧单文件，绝不扫描或删除目录。
                names.append(previous)
            for name in names:
                try:
                    self._path(name).unlink(missing_ok=True)
                except (OSError, ValueError):
                    # 清理失败不遮盖原始写入异常，也不把已提交的成功改报为失败。
                    pass

    def copy_verified(self, key: dict, destination: Path) -> None:
        """把已提交NPZ原压缩字节复制到本次暂存，不重新压缩或改变数值。

        正式调用方已先load或save全部数组；本方法重新核收据并验目标原字节SHA，
        随后prepare还会对目标执行完整np.load/数组合同。xb拒绝意外同名覆盖。
        未完成的目标只留在失败暂存中，由既有准备器回滚，绝不发布为成功特征。
        """
        receipt = self._receipt(self._key_hash(key))
        source = self._path(receipt['npz'])
        destination = Path(destination)
        with source.open('rb') as reader, destination.open('xb') as writer:
            shutil.copyfileobj(reader, writer, length=1024 * 1024)
        with destination.open('rb') as handle:
            if _sha256_file(handle) != receipt['npz_sha256']:
                raise ValueError('暂存NPZ与已提交缓存的原字节SHA不符')
