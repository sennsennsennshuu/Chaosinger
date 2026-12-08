"""有界 CPU 基础流水；按原始顺序产出，失败时完整收回本次线程。"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor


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

