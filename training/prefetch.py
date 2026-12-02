"""有界的一批 CUDA 预取；只搬运完整 batch，不改数值、时轴和采样游标。"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any
import torch
from training.batch_transport import HostBatch


def tensor_bytes(value: Any) -> int:
    """按实际张量计队列成本；重复引用只记一次，避免虚报显存需求。"""
    seen: set[int] = set()

    def visit(item: Any) -> int:
        if isinstance(item, HostBatch):
            return visit(item.data)
        if isinstance(item, torch.Tensor):
            if id(item) in seen:
                return 0
            seen.add(id(item))
            return item.numel() * item.element_size()
        if isinstance(item, Mapping):
            return sum(visit(child) for child in item.values())
        if isinstance(item, (tuple, list)):
            return sum(visit(child) for child in item)
        return 0
    return visit(value)


def _record_stream(value: Any, stream: torch.cuda.Stream) -> None:
    if isinstance(value, torch.Tensor) and value.device.type == 'cuda':
        value.record_stream(stream)
    elif isinstance(value, Mapping):
        for child in value.values():
            _record_stream(child, stream)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _record_stream(child, stream)


class DevicePrefetch:
    """独立 stream 复制一批；退出排空 stream，预读不等于已消费样本。

    DataLoader 的 CPU 预读仍受其 worker/prefetch_factor 约束。本层不会创建
    第二个数据集或无限队列；是否启用由实际显存余量和最大 batch 字节控制。
    """

    def __init__(self, iterator, device: torch.device, transfer):
        if device.type != 'cuda':
            raise ValueError('DevicePrefetch 仅用于 CUDA')
        self.iterator, self.device, self.transfer = iterator, device, transfer
        self.stream = torch.cuda.Stream(device=device)
        self.pending = None
        self.exhausted = False
        self._preload()

    def _preload(self) -> None:
        try:
            cpu_batch = next(self.iterator)
        except StopIteration:
            self.exhausted = True
            self.pending = None
            return
        with torch.cuda.stream(self.stream):
            self.pending = self.transfer(cpu_batch, self.device)

    def __iter__(self):
        return self

    def __next__(self):
        if self.exhausted:
            raise StopIteration
        current = torch.cuda.current_stream(self.device)
        current.wait_stream(self.stream)
        batch = self.pending
        _record_stream(batch, current)
        self._preload()
        return batch

    def close(self):
        self.stream.synchronize()
        self.pending = None
