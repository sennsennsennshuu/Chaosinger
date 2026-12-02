"""有明确样本账本的多进程训练辅助；不在导入时建立通信或启动子进程。

自动选择发生在训练启动时。CUDA 拓扑运行中保持固定，CPU/内存/预取资源
可以另行调整；不能为了增加设备把已经提交的优化器更新重复计算一遍。
"""
from __future__ import annotations

from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any
import os
import platform
import tempfile

import torch
import torch.distributed as dist


def requested_processes(config) -> int:
    """显式数量优先；auto 仅使用可见 CUDA，CPU 默认一个进程。"""
    devices = config.training.devices
    if devices == 'auto':
        if config.training.device != 'cpu' and torch.cuda.is_available():
            return max(1, torch.cuda.device_count())
        return 1
    count = int(devices)
    if (config.training.device != 'cpu' and torch.cuda.is_available()
            and count > torch.cuda.device_count()):
        raise ValueError('请求的 GPU 进程数超过当前可见 GPU 数量')
    return count


class DistributedContext:
    """torchrun 和项目自动 spawn 共用上下文，单进程调用为真正的 no-op。"""

    def __init__(self, config):
        self.rank = int(os.environ.get('RANK', '0'))
        self.local_rank = int(os.environ.get('LOCAL_RANK', '0'))
        self.world_size = int(os.environ.get('WORLD_SIZE', '1'))
        self.owned = False
        self.backend = None
        if self.world_size < 1 or not 0 <= self.rank < self.world_size:
            raise ValueError('分布式 RANK/WORLD_SIZE 无效')
        if self.active:
            cuda = config.training.device != 'cpu' and torch.cuda.is_available()
            if cuda:
                if self.local_rank >= torch.cuda.device_count():
                    raise ValueError('LOCAL_RANK 对应的 GPU 不可见')
                torch.cuda.set_device(self.local_rank)
            backend = config.training.distributed_backend
            if backend == 'auto':
                backend = 'nccl' if cuda and dist.is_nccl_available() and platform.system() != 'Windows' else 'gloo'
            if backend == 'nccl' and (not cuda or not dist.is_nccl_available()):
                raise RuntimeError('当前环境不能使用 NCCL，请选择 auto 或 gloo')
            if not dist.is_initialized():
                dist.init_process_group(backend, init_method=os.environ.get('CHAOS_DISTRIBUTED_INIT', 'env://'),
                                        rank=self.rank, world_size=self.world_size,
                                        timeout=timedelta(minutes=15))
                self.owned = True
            if dist.get_rank() != self.rank or dist.get_world_size() != self.world_size:
                raise RuntimeError('已有通信组与启动参数不一致')
            self.backend = dist.get_backend()

    @property
    def active(self):
        return self.world_size > 1

    @property
    def primary(self):
        return self.rank == 0

    def barrier(self):
        if self.active:
            dist.barrier()

    def broadcast(self, value):
        if not self.active:
            return value
        values = [value if self.primary else None]
        dist.broadcast_object_list(values, src=0)
        return values[0]

    def gather(self, value):
        if not self.active:
            return [value]
        values = [None] * self.world_size
        dist.all_gather_object(values, value)
        return values

    def reduce_totals(self, values, device):
        tensor = torch.tensor(values, dtype=torch.long, device=device)
        if self.active:
            dist.all_reduce(tensor)
        return tensor.cpu().tolist()

    def average_metrics(self, values, *, active, active_ranks, device):
        if not self.active:
            return values
        names = sorted(values)
        tensor = torch.tensor([values[name] if active else 0.0 for name in names],
                              dtype=torch.float64, device=device)
        dist.all_reduce(tensor)
        return dict(zip(names, (tensor / active_ranks).cpu().tolist(), strict=True))

    def wrap(self, model, device):
        if not self.active:
            return model
        from torch.nn.parallel import DistributedDataParallel
        return DistributedDataParallel(model, device_ids=[self.local_rank] if device.type == 'cuda' else None,
                                       broadcast_buffers=False, find_unused_parameters=True)

    def sync_model(self, model):
        if self.active:
            for value in model.state_dict().values():
                dist.broadcast(value, src=0)

    def accumulation_context(self, model, final: bool):
        return model.no_sync() if self.active and not final else nullcontext()

    def close(self):
        if self.owned and dist.is_initialized():
            dist.destroy_process_group()
            self.owned = False


class RankBatchSampler:
    """把确定的完整批次分派给各 rank；余数使用显式零损失占位，绝不重复学习。

    一个分布式 microstep 最多消费 world_size 个原始微批次。计数明确写入
    exposure；占位只维持 DDP 通信形状，其音频和标签均不计曝光、不更新证据。
    """

    def __init__(self, base, rank: int, world_size: int):
        if world_size < 2 or not 0 <= rank < world_size:
            raise ValueError('RankBatchSampler 需要合法的多进程 rank')
        self.base, self.rank, self.world_size = base, rank, world_size
        self.cursor = 0
        self.consumed_batches = 0
        self._plan()

    @property
    def epoch(self):
        return self.base.epoch

    @property
    def active(self):
        return self._active[self.cursor] if self.cursor < len(self.batches) else False

    @property
    def active_ranks(self):
        return min(self.world_size, len(self.base.batches) - self.cursor * self.world_size)

    def _plan(self):
        self.batches, self._active = [], []
        for start in range(0, len(self.base.batches), self.world_size):
            index = start + self.rank
            active = index < len(self.base.batches)
            self.batches.append(self.base.batches[index] if active else self.base.batches[0])
            self._active.append(active)

    def __iter__(self):
        yield from self.batches[self.cursor:]

    def __len__(self):
        return len(self.batches) - self.cursor

    def commit(self):
        if self.cursor >= len(self.batches):
            raise RuntimeError('分布式 sampler 游标越界')
        self.cursor += 1
        self.consumed_batches += 1

    def next_epoch(self):
        if self.cursor != len(self.batches):
            raise RuntimeError('尚有批次未完成，不能切换分布式 epoch')
        self.base.cursor = len(self.base.batches)
        self.base.consumed_batches += len(self.base.batches)
        self.base.next_epoch()
        self.cursor = 0
        self._plan()

    def state_dict(self):
        return {'rank': self.rank, 'world_size': self.world_size,
                'cursor': self.cursor, 'consumed_batches': self.consumed_batches,
                'base': self.base.state_dict()}

    def load_state_dict(self, state):
        if (not isinstance(state, dict) or set(state) != set(self.state_dict())
                or state['rank'] != self.rank or state['world_size'] != self.world_size):
            raise ValueError('分布式 sampler 拓扑与断点不一致')
        self.base.load_state_dict(state['base'])
        self._plan()
        cursor, consumed = state['cursor'], state['consumed_batches']
        if (type(cursor) is not int or not 0 <= cursor <= len(self.batches)
                or type(consumed) is not int or consumed < cursor
                or (self.epoch == 0 and consumed != cursor)
                or self.base.cursor != 0):
            raise ValueError('分布式 sampler 消费位置无效')
        self.cursor, self.consumed_batches = cursor, consumed


def _worker(rank, config_values, resume, restart, world_size, init_method, loader_workers):
    """spawn 入口必须在模块顶层，Windows 子进程不会重新进入 CLI。"""
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world_size),
                      CHAOS_DISTRIBUTED_INIT=init_method)
    from basics.config import config_from_dict
    from training.runner import run_training
    run_training(config_from_dict(config_values), resume, restart=restart, loader_workers=loader_workers)


def launch(config, resume, restart=False, *, loader_workers=None):
    from basics.config import project_path
    count = requested_processes(config)
    root = project_path('artifacts', output=True)
    root.mkdir(exist_ok=True)
    # 文件通信只使用本任务临时目录；退出时由 TemporaryDirectory 清理自身文件。
    with tempfile.TemporaryDirectory(prefix='.distributed_', dir=root) as directory:
        init_method = (Path(directory) / 'store').resolve().as_uri()
        torch.multiprocessing.spawn(_worker, args=(config.to_dict(), str(resume) if resume else None,
                                                   restart, count, init_method, loader_workers),
                                    nprocs=count, join=True)
    return {'step': config.training.max_steps, 'output_dir': config.training.output_dir,
            'world_size': count, 'latest': str(Path(config.training.output_dir) / 'latest.json')}
