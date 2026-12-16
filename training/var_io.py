"""VAR 只读并行输入。按采样器顺序交付，预取行为绝不能提交训练游标。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import multiprocessing
import threading

import torch
from torch.utils.data import DataLoader


class ThreadLoader:
    """spawn 下清单和 DUR 谱表可能很大；仅读共享元数据，每线程独立 seek 句柄。

    浅拷贝使用 FrozenFeatureReader 的序列化约定，重新建立锁和首次验签集合。
    训练增强只依赖 (epoch, index)，因此先读完的批次也不会改变模型随机流。
    """
    def __init__(self, dataset, groups, collate, workers, prefetch, pin):
        self.dataset, self.groups, self.collate = dataset, groups, collate
        self.limit, self.pin = workers * prefetch, pin
        self.local = threading.local()
        self.readers = []
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='var-read')

    def _read(self, indices):
        if not hasattr(self.local, 'dataset'):
            data = copy(self.dataset)
            data.reader = copy(self.dataset.reader)
            self.readers.append(data.reader)
            self.local.dataset = data
        result = self.collate([self.local.dataset[i] for i in indices])
        if self.pin:
            result = {k: x.pin_memory() if torch.is_tensor(x) else x for k, x in result.items()}
        return result

    def __iter__(self):
        queue = deque()
        try:
            for ids in self.groups:
                queue.append(self.pool.submit(self._read, ids))
                if len(queue) >= self.limit:
                    yield queue.popleft().result()
            while queue:
                yield queue.popleft().result()
        finally:
            for job in queue:
                job.cancel()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        for reader in self.readers:
            reader.close()
        self.readers.clear()


def make_loader(dataset, groups, collate, workers, seed, *, prefetch=2, pin=False):
    """fork 平台保留云端的持久进程，其他平台共享索引，不复制整份数据集。"""
    if workers and multiprocessing.get_start_method() != 'fork':
        return ThreadLoader(dataset, groups, collate, workers, prefetch, pin)
    options = dict(prefetch_factor=prefetch, persistent_workers=True) if workers else {}
    return DataLoader(dataset, batch_sampler=groups, collate_fn=collate, num_workers=workers,
                      pin_memory=pin, generator=torch.Generator().manual_seed(seed), **options)


def close_loader(loader):
    if isinstance(loader, ThreadLoader):
        loader.close()
    elif getattr(loader, '_iterator', None) is not None:
        loader._iterator._shutdown_workers()
