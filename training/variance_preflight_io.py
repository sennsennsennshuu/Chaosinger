"""VAR 预检的有界 CPU 并行扫描；不缓存或跳过任何原始数组校验。

这里只复用生产 ``_scan_feature``，不复制其校验逻辑。两个 spawn 进程各自
持有只读 FeatureStore；不跨进程传 HDF5 句柄，不把整句数组搬回主进程。
调用端仍负责完整 manifest/歌曲分组/容器 SHA/analysis/状态锚的封口检查。
本模块没有导入时执行、副作用、GPU 路径或持久化“已验证”缓存。
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import atexit
import multiprocessing
import os


_STORE = None
_CONFIG = None
_TABLES = None


def _initialise(config_values, tables):
    """子进程只配置自身线程，保持总并发最多两个 CPU 执行者。"""
    global _STORE, _CONFIG, _TABLES
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    import torch
    from basics.config import config_from_dict
    from training.data import FeatureStore

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _CONFIG, _TABLES = config_from_dict(config_values), tables
    _STORE = FeatureStore()
    atexit.register(_STORE.close)


def _scan(rows, config, tables, store):
    """逐条调用原检查器，返回小型摘要；完整数组仍在当前进程验 SHA。"""
    from training.runner import _empty_coverage, _scan_feature

    result = []
    for record in rows:
        path = store.path(record)
        # 主线仍需保持全扫描首尾 stat 和原容器 SHA；这里同时保留逐条
        # 前后身份守卫，不能把并行扫描解释成只验 manifest 里的旧摘要。
        before = path.stat()
        coverage = _empty_coverage()
        frames = _scan_feature(path, record, config, tables, coverage, store=store)
        after = path.stat()
        fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
        if any(getattr(before, name) != getattr(after, name) for name in fields):
            raise RuntimeError(f'预检读取期间特征文件被修改：{record["feature"]}')
        result.append((record, frames, coverage))
    return result


def _scan_worker(rows):
    return _scan(rows, _CONFIG, _TABLES, _STORE)


def iter_manifest_preflight(manifest, config, tables, *, store, container_files):
    """供 VAR 原预检使用：扫描前封存源身份，按清单行号交回完整检查结果。

    Acoustic 不调用此入口，继续在原主进程逐条读取。外层 runner 仍执行
    原 manifest 首尾 SHA、唯一 UID、分组和完整容器摘要等所有封口检查。
    """
    import json
    from training.runner import _json_unique

    numbered_records, identities = [], {}
    with manifest.open(encoding='utf-8-sig') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line, object_pairs_hook=_json_unique)
            if (not isinstance(record, dict)
                    or any(not isinstance(record.get(key), str) or not record[key]
                           for key in ('uid', 'dataset', 'singer', 'group', 'feature'))):
                raise ValueError(f'{manifest.name}:{line_number} 缺少 uid/dataset/singer/group/feature 字符串')
            path = store.path(record)
            before = path.stat()
            identities.setdefault(path, before)
            if store.is_indexed(record):
                container_files.setdefault(path, before)
            numbered_records.append((line_number, record))
    scans = iter_verified_features((row for _, row in numbered_records), config, tables, workers=2)
    try:
        for (line_number, record), (checked, frames, coverage) in zip(numbered_records, scans, strict=True):
            if checked != record:
                raise RuntimeError('并行预检结果与原清单的条目/顺序不同')
            yield line_number, record, (frames, coverage)
        for path, before in identities.items():
            after = path.stat()
            fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
            if any(getattr(before, name) != getattr(after, name) for name in fields):
                raise RuntimeError('并行预检期间特征文件被修改')
    finally:
        scans.close()


def iter_verified_features(records, config, tables, *, workers=2, chunk_size=128):
    """按原顺序返回 ``(record, frames, coverage)``，逐条保留原检查结果。

    workers 只接受 1 或 2。串行路径也执行相同生产检查，可作数值/拒绝
    对照。并行最多预取 ``2*workers`` 个小块；即使输入是完整大 manifest，
    也不会预先序列化整个数据集，更不会传输 Mel/波形数组。必须穷尽迭代
    才算所提供记录全部验过；调用方不能把提前关闭的迭代器当完整验收。
    """
    if type(workers) is not int or workers not in (1, 2):
        raise ValueError('预检仅允许1或2个CPU工作进程')
    if type(chunk_size) is not int or not 1 <= chunk_size <= 512:
        raise ValueError('预检小块条数必须为1..512')
    config_values = config.to_dict()
    fixed_tables = deepcopy(tables)
    source = iter(records)

    def chunks():
        while True:
            block = []
            for _ in range(chunk_size):
                try:
                    block.append(deepcopy(next(source)))
                except StopIteration:
                    break
            if not block:
                return
            yield block

    if workers == 1:
        from training.data import FeatureStore
        with FeatureStore() as store:
            for block in chunks():
                yield from _scan(block, config, fixed_tables, store)
        return

    # h5py 的原生全局锁使线程池难以并行元数据检查，因此明确使用 spawn。
    # 初始化不实例化模型，不加载checkpoint，也不调用任何CUDA API。
    with ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'), initializer=_initialise,
            initargs=(config_values, fixed_tables)) as pool:
        pending = deque()
        blocks = iter(chunks())
        try:
            for _ in range(2 * workers):
                block = next(blocks, None)
                if block is not None:
                    pending.append(pool.submit(_scan_worker, block))
            while pending:
                # 按提交顺序取得结果，保持原清单顺序、错误传播和统计分母。
                values = pending.popleft().result()
                block = next(blocks, None)
                if block is not None:
                    pending.append(pool.submit(_scan_worker, block))
                yield from values
        finally:
            # 失败不降级串行、不吞异常；只取消尚未运行的本模块工作块。
            for future in pending:
                future.cancel()
