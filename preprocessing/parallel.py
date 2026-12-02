"""有界 CPU 流水与单实例音高观察器；不改变切片、特征或训练标签。"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading


def ordered_bounded_map(function, items, workers):
    """最多 workers 条在途，按原始顺序产出；失败先收回工作线程再交外层回滚。

    不使用 executor.map 的无界提前提交，也不在此处吞异常。消费者中断后，
    未开始的工作取消，已开始工作完整退出，保证外层清理 staging 时没有后台写入。
    """
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError('workers 必须是 1..32 的整数')
    if workers == 1:
        for item in items:
            yield function(item)
        return
    iterator = iter(items)
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='prepare')
    pending = deque()
    try:
        for _ in range(workers):
            try:
                item = next(iterator)
            except StopIteration:
                break
            pending.append(executor.submit(function, item))
        while pending:
            result = pending.popleft().result()
            yield result
            try:
                item = next(iterator)
            except StopIteration:
                continue
            pending.append(executor.submit(function, item))
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


class SerializedPitch:
    """线程间共享一个 RMVPE，锁覆盖返回值和 CUDA 完成，不复制模型或改算法。"""

    def __init__(self, extractor):
        self.extractor = extractor
        self._lock = threading.Lock()

    @property
    def device(self):
        # 工程测试或自有观察器未暴露设备时，沿用准备器原本的 CPU 默认值。
        return getattr(self.extractor, 'device', 'cpu')

    @property
    def model(self):
        return self.extractor.model

    def extract(self, *args, **kwargs):
        with self._lock:
            result = self.extractor.extract(*args, **kwargs)
            if str(self.device).startswith('cuda'):
                import torch
                torch.cuda.synchronize(self.device)
            return result
