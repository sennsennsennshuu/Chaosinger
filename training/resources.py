"""真实资源观测及不改变训练数学合同的有界执行资源控制。

本模块只调整 CPU 执行线程、DataLoader 的读取并发和有界预取；不会修改
batch、梯度累积、样本顺序、精度、模型规模或注意力范围。observe 只提建议，
apply_pending 必须由训练主线程在安全边界调用，绝不热改存活的 DataLoader。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import csv
import io
import math
from pathlib import Path, PurePosixPath
import sys
import shutil
import subprocess
import threading
import time
from typing import Any, Mapping


MIB = 1024 ** 2
GIB = 1024 ** 3
STATE_FORMAT = 'chaosinger.adaptive-resources.v1'


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    """布尔值不能冒充整数；对外状态也使用同一个验证入口。"""
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} 必须是 >= {minimum} 的整数')
    return value


def _number(value: Any, name: str, minimum: float = 0.0, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} 必须是有限数')
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f'{name} 超出合法范围')
    return float(value)


def _cpuset_count(value: str) -> int | None:
    """解析内核的 0-3,8 格式；空串表示本级未设置，不猜测核数或 CPU 品牌。"""
    if not value.strip():
        return None
    cpus = set()
    for part in value.strip().split(','):
        bounds = part.split('-')
        if len(bounds) == 1 and bounds[0].isdigit():
            cpus.add(int(bounds[0]))
        elif len(bounds) == 2 and all(item.isdigit() for item in bounds):
            first, last = map(int, bounds)
            if last < first:
                raise ValueError('cpuset 范围反向')
            cpus.update(range(first, last + 1))
        else:
            raise ValueError('cpuset 格式无效')
    return len(cpus) or None


def effective_cpu_budget(logical: int, physical: int | None, *,
                         cgroup_root=None, platform_name=None) -> int:
    """取已受 affinity 限制的核数、cpuset 与 CFS quota 下限。

    无 Linux cgroup 时沿用物理核优先、未知则逻辑核的既有规则。
    quota/period 为 CPU 时间配额，向下取整且至少保留一条执行线程。
    容器的挂载根可能已映射到本 cgroup，因此根和实际成员路径都要检查；
    同时读取祖先，不能因本级 cpu.max=max 就忽略更紧的父级配额。
    """
    limit = max(1, min(logical, physical or logical))
    if (sys.platform if platform_name is None else platform_name) != 'linux':
        return limit
    root = Path('/sys/fs/cgroup') if cgroup_root is None else Path(cgroup_root)

    def read(path):
        try:
            return path.read_text(encoding='ascii').strip()
        except (FileNotFoundError, PermissionError, OSError):
            return None

    def hierarchy(base, relative=''):
        current = base / relative.lstrip('/')
        if not current.is_relative_to(base):
            return [base]
        result = []
        while True:
            result.append(current)
            if current == base:
                return result
            current = current.parent

    # 真实探测才读取 /proc；独立测试根只描述该夹具的文件，不引入宿主限制。
    memberships = read(Path('/proc/self/cgroup')) if cgroup_root is None else None
    candidates = set(hierarchy(root))
    v1_cpu = {root / 'cpu', root / 'cpu,cpuacct', root}
    v1_cpuset = {root / 'cpuset', root}
    for line in (memberships or '').splitlines():
        fields = line.split(':', 2)
        if len(fields) != 3:
            continue
        _, controllers, relative = fields
        if not controllers:
            candidates.update(hierarchy(root, relative))
        elif 'cpu' in controllers.split(','):
            for mount in (root / 'cpu', root / 'cpu,cpuacct'):
                v1_cpu.update(hierarchy(mount, relative))
        elif 'cpuset' in controllers.split(','):
            v1_cpuset.update(hierarchy(root / 'cpuset', relative))
    for directory in candidates:
        value = read(directory / 'cpu.max')
        if value:
            parts = value.split()
            if len(parts) != 2:
                raise ValueError('cpu.max 格式无效')
            quota, period = parts
            if quota != 'max':
                quota, period = int(quota), int(period)
                if quota <= 0 or period <= 0:
                    raise ValueError('cpu.max 配额必须为正数')
                limit = min(limit, max(1, quota // period))
        for name in ('cpuset.cpus.effective', 'cpuset.cpus'):
            value = read(directory / name)
            count = _cpuset_count(value) if value is not None else None
            if count:
                limit = min(limit, count)
    for directory in v1_cpu:
        quota, period = read(directory / 'cpu.cfs_quota_us'), read(directory / 'cpu.cfs_period_us')
        if quota is not None and period is not None and int(quota) > 0:
            if int(period) <= 0:
                raise ValueError('cpu.cfs_period_us 必须为正数')
            limit = min(limit, max(1, int(quota) // int(period)))
    for directory in v1_cpuset:
        for name in ('cpuset.effective_cpus', 'cpuset.cpus'):
            value = read(directory / name)
            count = _cpuset_count(value) if value is not None else None
            if count:
                limit = min(limit, count)
    return limit


def effective_memory_budget(host_total: int | None, host_available: int | None, *,
                            cgroup_root=None, platform_name=None, memberships=None,
                            mountinfo=None, errors: list[str] | None = None
                            ) -> tuple[int | None, int | None]:
    """将宿主 RAM 收紧为当前进程可见 cgroup 的有效容量/可用量上界。

    每个有限祖先分别计算 limit-current+已读取的 inactive_file，再与宿主
    available 取小；不能只挑最小 limit，否则会漏掉兄弟进程挤满祖先的压力。
    缺 stat 不增加回收量；已知有限限制但 current 未知时 available=None，
    让既有资源控制器保守处理。不会使用 swap、active_file 或猜测的缓存容量。
    自定义测试根不会读取本机 /proc；memberships/mountinfo 可注入内核文本。
    """
    total = host_total
    available = host_available
    if total is not None:
        _integer(total, 'host_total')
    if available is not None:
        _integer(available, 'host_available')
    if (sys.platform if platform_name is None else platform_name) != 'linux':
        return total, min(available, total) if available is not None and total is not None else available
    root = Path('/sys/fs/cgroup') if cgroup_root is None else Path(cgroup_root)
    unknown_constraint = False

    def note(path, reason):
        if errors is not None:
            errors.append(f'cgroup_memory:{path.name}:{reason}')

    def read(path, *, constraint=False):
        nonlocal unknown_constraint
        try:
            return path.read_text(encoding='ascii').strip()
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError) as error:
            note(path, type(error).__name__)
            unknown_constraint |= constraint
            return None

    def hierarchy(base, relative):
        relative_path = Path(relative.lstrip('/'))
        if relative_path.drive or relative_path.root or '..' in relative_path.parts:
            return [base]
        current = base / relative_path
        result = []
        while True:
            result.append(current)
            if current == base:
                return result
            current = current.parent

    if memberships is None and cgroup_root is None:
        memberships = read(Path('/proc/self/cgroup'), constraint=True)
    if mountinfo is None and cgroup_root is None:
        mountinfo = read(Path('/proc/self/mountinfo'), constraint=True)
    members = []
    for line in (memberships or '').splitlines():
        fields = line.split(':', 2)
        if len(fields) == 3:
            if not fields[1]:
                members.append(('v2', fields[2]))
            elif 'memory' in fields[1].split(','):
                members.append(('v1', fields[2]))
    directories = {('v2', root): True}
    has_v1_member = any(kind == 'v1' for kind, _ in members)
    for base in (root / 'memory', root):
        directories[('v1', base)] = not has_v1_member

    def add(kind, base, relative):
        for index, directory in enumerate(hierarchy(base, relative)):
            key = (kind, directory)
            directories[key] = directories.get(key, False) or index == 0

    for kind, relative in members:
        add(kind, root if kind == 'v2' else root / 'memory', relative)
    # mountinfo 的挂载根可能不是 /，必须先剥除该前缀再映射成员路径。
    def unescape(value):
        for escaped, decoded in (('\\040', ' '), ('\\011', '\t'), ('\\134', '\\')):
            value = value.replace(escaped, decoded)
        return value

    for line in (mountinfo or '').splitlines():
        parts = line.split(' - ', 1)
        if len(parts) != 2:
            continue
        left, right = parts[0].split(), parts[1].split()
        if len(left) < 5 or len(right) < 3:
            continue
        kind = ('v2' if right[0] == 'cgroup2' else 'v1'
                if right[0] == 'cgroup' and 'memory' in right[2].split(',') else None)
        if kind is None:
            continue
        for member_kind, relative in members:
            if member_kind != kind:
                continue
            try:
                suffix = PurePosixPath(relative).relative_to(PurePosixPath(unescape(left[3])))
            except ValueError:
                continue
            add(kind, Path(unescape(left[4])), suffix.as_posix())

    for (kind, directory), leaf in sorted(directories.items(), key=lambda item: str(item[0])):
        if kind == 'v1' and not leaf and read(directory / 'memory.use_hierarchy') == '0':
            continue
        limit_file = directory / ('memory.max' if kind == 'v2' else 'memory.limit_in_bytes')
        raw = read(limit_file, constraint=True)
        if raw is None or raw == 'max' or (kind == 'v1' and raw == '-1'):
            continue
        if not raw.isascii() or not raw.isdecimal():
            unknown_constraint = True
            note(limit_file, 'invalid_limit')
            continue
        limit = int(raw)
        # v1 LONG_MAX 按页对齐的巨大数字是内核的无限制哨兵，不能当真实 RAM。
        if kind == 'v1' and limit >= 2 ** 60:
            continue
        total = limit if total is None else min(total, limit)
        usage_file = directory / ('memory.current' if kind == 'v2' else 'memory.usage_in_bytes')
        raw_usage = read(usage_file)
        if raw_usage is None or not raw_usage.isascii() or not raw_usage.isdecimal():
            unknown_constraint = True
            note(usage_file, 'unknown_current')
            continue
        current = int(raw_usage)
        counters = {}
        for line in (read(directory / 'memory.stat') or '').splitlines():
            fields = line.split()
            if fields and fields[0] in ('inactive_file', 'total_inactive_file'):
                key = fields[0]
                # 重复/坏计数不可作为回收额度；没有计数时按零处理。
                if key in counters:
                    counters[key] = None
                else:
                    counters[key] = (int(fields[1]) if len(fields) == 2 and
                                     fields[1].isascii() and fields[1].isdecimal() else None)
        counter = counters.get('inactive_file')
        if kind == 'v1' and counters.get('total_inactive_file') is not None:
            counter = counters['total_inactive_file']
        # 大于本次 current 的回收量无法核实，可能是竞态或异常数据；宁可不
        # 计回收，也不能把整个 current 擅自当成可释放页来放大可用容量。
        reclaimable = counter if counter is not None and counter <= current else 0
        if counter is not None and counter > current:
            note(directory / 'memory.stat', 'inactive_file_exceeds_current')
        headroom = max(0, min(limit, limit - current + reclaimable))
        if available is not None:
            available = min(available, headroom)
    if unknown_constraint:
        available = None
    if available is not None:
        available = max(0, min(available, total)) if total is not None else max(0, available)
    return total, available


@dataclass(frozen=True)
class ResourceSnapshot:
    """一次观测；百分比为 0..100，字节是整数，未知值永远为 None。

    cpu_percent 是系统各逻辑核归一后的负载；process_cpu_percent 遵循 psutil
    的单核=100%口径，可以超过100%。子进程 RSS 含共享页，只供保守预算，
    不能把它与系统 used RAM 相加后冒称独占内存。timestamp 使用单调时钟。
    """

    timestamp: float
    logical_cpus: int
    physical_cpus: int | None
    cpu_percent: float | None
    process_cpu_percent: float | None
    ram_total_bytes: int | None
    ram_available_bytes: int | None
    process_rss_bytes: int | None
    children_rss_bytes: int | None = None
    max_child_rss_bytes: int | None = None
    gpu_utilization: float | None = None
    gpu_memory_total_bytes: int | None = None
    gpu_memory_used_bytes: int | None = None
    gpu_allocated_bytes: int | None = None
    gpu_reserved_bytes: int | None = None
    gpu_name: str | None = None
    gpu_uuid: str | None = None
    gpu_sampled_at: float | None = None
    errors: tuple[str, ...] = ()
    # 实际可调度预算独立记录，不能把宿主核数误称为容器租用核数。
    cpu_budget: int | None = None
    # ram_* 是有效预算；宿主原始观测另存，避免把节点容量误称为容器容量。
    host_ram_total_bytes: int | None = None
    host_ram_available_bytes: int | None = None

    def __post_init__(self) -> None:
        _number(self.timestamp, 'timestamp')
        _integer(self.logical_cpus, 'logical_cpus', 1)
        if self.cpu_budget is not None:
            _integer(self.cpu_budget, 'cpu_budget', 1)
        if self.physical_cpus is not None:
            _integer(self.physical_cpus, 'physical_cpus', 1)
        for key in ('cpu_percent', 'gpu_utilization'):
            if getattr(self, key) is not None:
                _number(getattr(self, key), key, maximum=100)
        if self.process_cpu_percent is not None:
            _number(self.process_cpu_percent, 'process_cpu_percent')
        for key in ('ram_total_bytes', 'ram_available_bytes', 'process_rss_bytes',
                    'children_rss_bytes', 'max_child_rss_bytes', 'gpu_memory_total_bytes',
                    'gpu_memory_used_bytes', 'gpu_allocated_bytes', 'gpu_reserved_bytes',
                    'host_ram_total_bytes', 'host_ram_available_bytes'):
            if getattr(self, key) is not None:
                _integer(getattr(self, key), key)
        if (self.ram_total_bytes is not None and self.ram_available_bytes is not None
                and self.ram_available_bytes > self.ram_total_bytes):
            raise ValueError('可用 RAM 不能超过总 RAM')
        if (self.gpu_memory_total_bytes is not None and self.gpu_memory_used_bytes is not None
                and self.gpu_memory_used_bytes > self.gpu_memory_total_bytes):
            raise ValueError('GPU used 不能超过 GPU total')
        if (self.host_ram_total_bytes is not None and self.host_ram_available_bytes is not None
                and self.host_ram_available_bytes > self.host_ram_total_bytes):
            raise ValueError('宿主可用 RAM 不能超过宿主总 RAM')
        if self.gpu_sampled_at is not None:
            _number(self.gpu_sampled_at, 'gpu_sampled_at', maximum=self.timestamp)

    @property
    def gpu_free_bytes(self) -> int | None:
        if self.gpu_memory_total_bytes is None or self.gpu_memory_used_bytes is None:
            return None
        return self.gpu_memory_total_bytes - self.gpu_memory_used_bytes

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResourceMonitor:
    """非阻塞 CPU 取样、真实 RAM/RSS 与限频、有超时的选卡 GPU 探针。

    CUDA 的设备总显存来自 torch，利用率优先取 nvidia-smi。使用 torch 提供的
    UUID 选择同一物理卡，因此 CUDA_VISIBLE_DEVICES 重映射不等同 SMI 的卡号。
    没有 nvidia-smi、UUID 或权限时，GPU utilization=None，绝不填 0。
    取样不执行 synchronize、不清 CUDA 缓存、不分配训练张量。
    """

    def __init__(self, device: Any = 'cpu', *, gpu_poll_interval: float = 5.0,
                 gpu_timeout: float = 1.0, clock=time.monotonic):
        try:
            import psutil
        except ImportError as error:
            raise RuntimeError('真实资源监测需要在当前项目环境安装 psutil') from error
        self._psutil = psutil
        self._process = psutil.Process()
        self._clock = clock
        self.device = str(device)
        if self.device != 'cpu' and self.device != 'cuda' and not (
                self.device.startswith('cuda:') and self.device[5:].isdigit()):
            raise ValueError('资源监测目前只接受 cpu 或明确的 cuda 设备')
        self.gpu_poll_interval = _number(gpu_poll_interval, 'gpu_poll_interval', .1)
        self.gpu_timeout = _number(gpu_timeout, 'gpu_timeout', .01, 10)
        self._sample_thread = threading.get_ident()
        self._cpu_timestamp = clock()
        # psutil 的第一次非阻塞 CPU 读数没有有效采样区间，先建立基线。
        psutil.cpu_percent(interval=None)
        self._process.cpu_percent(interval=None)
        self._gpu_timestamp: float | None = None
        self._gpu_values: dict[str, Any] = {}
        self._gpu_errors: tuple[str, ...] = ()

    @staticmethod
    def _error(errors: list[str], name: str, error: Exception) -> None:
        errors.append(f'{name}:{type(error).__name__}')

    @staticmethod
    def _smi_number(value: str, *, percent: bool = False) -> float | int | None:
        """驱动的 N/A 与异常值均为未知，不以零代替。"""
        try:
            result = float(value.strip())
        except (ValueError, TypeError):
            return None
        if not math.isfinite(result) or result < 0 or (percent and result > 100):
            return None
        return result if percent else int(result * MIB)

    def _query_gpu(self, now: float) -> None:
        """每轮先清旧观测；驱动失败后不会继续宣称上轮利用率仍然有效。"""
        self._gpu_timestamp = now
        self._gpu_values = {}
        errors: list[str] = []
        try:
            import torch
            if not torch.cuda.is_available():
                self._gpu_errors = ('cuda:unavailable',)
                return
            device = torch.device(self.device)
            index = torch.cuda.current_device() if device.index is None else device.index
            properties = torch.cuda.get_device_properties(index)
            raw_uuid = str(getattr(properties, 'uuid', '') or '')
            gpu_uuid = raw_uuid if raw_uuid.startswith(('GPU-', 'MIG-')) else (
                'GPU-' + raw_uuid if raw_uuid else None)
            self._gpu_values.update(gpu_name=properties.name, gpu_uuid=gpu_uuid,
                                    gpu_memory_total_bytes=int(properties.total_memory),
                                    gpu_allocated_bytes=int(torch.cuda.memory_allocated(index)),
                                    gpu_reserved_bytes=int(torch.cuda.memory_reserved(index)))
            try:
                free, total = torch.cuda.mem_get_info(index)
                self._gpu_values.update(gpu_memory_total_bytes=int(total),
                                        gpu_memory_used_bytes=int(total - free))
            except Exception as error:
                self._error(errors, 'cuda_memory', error)
            executable = shutil.which('nvidia-smi')
            if executable is None or gpu_uuid is None:
                errors.append('gpu_utilization:probe_or_uuid_unavailable')
            else:
                command = [executable, '--id=' + gpu_uuid,
                           '--query-gpu=uuid,utilization.gpu,memory.used,memory.total',
                           '--format=csv,noheader,nounits']
                # Windows 禁止给遥测探针弹出可见控制台；不经过 shell 拼接命令。
                result = subprocess.run(command, capture_output=True, text=True, check=True,
                                        timeout=self.gpu_timeout,
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                rows = list(csv.reader(io.StringIO(result.stdout.strip())))
                if len(rows) != 1 or len(rows[0]) != 4 or rows[0][0].strip() != gpu_uuid:
                    raise ValueError('SMI 设备身份或列数不匹配')
                _, utilization, used, total = rows[0]
                self._gpu_values['gpu_utilization'] = self._smi_number(utilization, percent=True)
                used_bytes, total_bytes = self._smi_number(used), self._smi_number(total)
                if used_bytes is not None and total_bytes is not None and used_bytes <= total_bytes:
                    self._gpu_values.update(gpu_memory_used_bytes=used_bytes,
                                            gpu_memory_total_bytes=total_bytes)
                if self._gpu_values['gpu_utilization'] is None:
                    errors.append('gpu_utilization:unavailable')
        except Exception as error:
            self._error(errors, 'gpu_probe', error)
        self._gpu_errors = tuple(errors)

    def sample(self) -> ResourceSnapshot:
        now = self._clock()
        errors: list[str] = []
        cpu = process_cpu = total = available = rss = children_rss = largest_child = None
        host_total = host_available = None
        logical = self._psutil.cpu_count() or 1
        physical = self._psutil.cpu_count(logical=False)
        try:
            affinity = self._process.cpu_affinity()
            if affinity:
                logical = min(logical, len(affinity))
        except (AttributeError, NotImplementedError):
            pass
        except Exception as error:
            self._error(errors, 'cpu_affinity', error)
        if physical is not None:
            physical = min(physical, logical)
        try:
            if self._sample_thread != threading.get_ident():
                self._psutil.cpu_percent(interval=None)
                self._process.cpu_percent(interval=None)
                self._sample_thread = threading.get_ident()
                self._cpu_timestamp = now
            elif now - self._cpu_timestamp >= .1:
                cpu = float(self._psutil.cpu_percent(interval=None))
                process_cpu = float(self._process.cpu_percent(interval=None))
                self._cpu_timestamp = now
        except Exception as error:
            self._error(errors, 'cpu_load', error)
        try:
            memory = self._psutil.virtual_memory()
            host_total, host_available = int(memory.total), int(memory.available)
            total, available = effective_memory_budget(host_total, host_available, errors=errors)
        except Exception as error:
            self._error(errors, 'ram', error)
        try:
            rss = int(self._process.memory_info().rss)
        except Exception as error:
            self._error(errors, 'process_rss', error)
        try:
            sizes = []
            for child in self._process.children(recursive=True):
                try:
                    sizes.append(int(child.memory_info().rss))
                except self._psutil.NoSuchProcess:
                    continue
            children_rss, largest_child = sum(sizes), max(sizes, default=0)
        except Exception as error:
            self._error(errors, 'children_rss', error)
        if self.device.startswith('cuda'):
            if self._gpu_timestamp is None or now - self._gpu_timestamp >= self.gpu_poll_interval:
                self._query_gpu(now)
            errors.extend(self._gpu_errors)
        values = dict(self._gpu_values)
        # 设备整体读数限频；当前进程分配/保留量每次实时读，绝不重置峰值统计。
        if values:
            try:
                import torch
                values['gpu_allocated_bytes'] = int(torch.cuda.memory_allocated(self.device))
                values['gpu_reserved_bytes'] = int(torch.cuda.memory_reserved(self.device))
            except Exception as error:
                values['gpu_allocated_bytes'] = values['gpu_reserved_bytes'] = None
                self._error(errors, 'cuda_allocator', error)
        return ResourceSnapshot(timestamp=now, logical_cpus=logical, physical_cpus=physical,
                                cpu_budget=effective_cpu_budget(logical, physical),
                                cpu_percent=cpu, process_cpu_percent=process_cpu,
                                ram_total_bytes=total, ram_available_bytes=available,
                                host_ram_total_bytes=host_total, host_ram_available_bytes=host_available,
                                process_rss_bytes=rss, children_rss_bytes=children_rss,
                                max_child_rss_bytes=largest_child,
                                gpu_sampled_at=self._gpu_timestamp, errors=tuple(errors), **values)


@dataclass(frozen=True)
class ResourceSettings:
    """只包含执行资源；不提供 batch、精度或上下文等训练语义字段。"""

    cpu_threads: int = 1
    num_workers: int = 0
    prefetch_factor: int = 2
    pin_memory: bool = False
    cuda_prefetch: bool = False

    def __post_init__(self) -> None:
        _integer(self.cpu_threads, 'cpu_threads', 1)
        _integer(self.num_workers, 'num_workers')
        _integer(self.prefetch_factor, 'prefetch_factor', 1)
        if type(self.pin_memory) is not bool or type(self.cuda_prefetch) is not bool:
            raise ValueError('pin_memory/cuda_prefetch 必须为布尔值')

    def dataloader_kwargs(self) -> dict[str, Any]:
        """不接管 dataset/sampler/种子；worker 变化只能通过重建 iterator 生效。"""
        result: dict[str, Any] = {'num_workers': self.num_workers,
                                  'pin_memory': self.pin_memory, 'in_order': True,
                                  'persistent_workers': False}
        if self.num_workers:
            result.update(prefetch_factor=self.prefetch_factor, multiprocessing_context='spawn')
        return result


@dataclass(frozen=True)
class ResourceLimits:
    """可序列化控制边界；CPU/GPU 型号不参与任何规则。"""

    min_cpu_threads: int = 1
    max_cpu_threads: int | None = None
    min_workers: int = 0
    max_workers: int = 8
    min_prefetch_factor: int = 1
    max_prefetch_factor: int = 4
    max_inflight_batches: int = 16
    min_available_ram_bytes: int = 2 * GIB
    ram_reserve_fraction: float = .12
    worker_memory_floor_bytes: int = 512 * MIB
    worker_rss_multiplier: float = 1.25
    queue_ram_fraction: float = .25
    gpu_reserve_bytes: int = 512 * MIB
    gpu_reserve_fraction: float = .12
    cpu_low_percent: float = 70.0
    cpu_high_percent: float = 90.0
    gpu_low_percent: float = 85.0
    high_wait_fraction: float = .15
    stable_samples: int = 3
    sample_interval_seconds: float = 5.0
    cooldown_seconds: float = 30.0
    smoothing: float = .35

    def __post_init__(self) -> None:
        for key in ('min_cpu_threads', 'min_prefetch_factor', 'max_prefetch_factor',
                    'max_inflight_batches', 'stable_samples', 'worker_memory_floor_bytes'):
            _integer(getattr(self, key), key, 1)
        for key in ('min_workers', 'max_workers', 'min_available_ram_bytes', 'gpu_reserve_bytes'):
            _integer(getattr(self, key), key)
        if self.max_cpu_threads is not None:
            _integer(self.max_cpu_threads, 'max_cpu_threads', self.min_cpu_threads)
        if self.max_workers < self.min_workers or self.max_prefetch_factor < self.min_prefetch_factor:
            raise ValueError('资源上限不能小于下限')
        if self.min_workers * self.min_prefetch_factor > self.max_inflight_batches:
            raise ValueError('最小 worker/prefetch 已超过队列上限')
        for key in ('ram_reserve_fraction', 'queue_ram_fraction', 'gpu_reserve_fraction',
                    'high_wait_fraction', 'smoothing'):
            value = _number(getattr(self, key), key, maximum=1)
            if value <= 0:
                raise ValueError(f'{key} 必须大于零')
        for key in ('cpu_low_percent', 'cpu_high_percent', 'gpu_low_percent'):
            _number(getattr(self, key), key, maximum=100)
        if self.cpu_low_percent >= self.cpu_high_percent:
            raise ValueError('CPU 扩容阈值必须低于减载阈值')
        _number(self.worker_rss_multiplier, 'worker_rss_multiplier', 1)
        _number(self.sample_interval_seconds, 'sample_interval_seconds', .001)
        _number(self.cooldown_seconds, 'cooldown_seconds')


@dataclass(frozen=True)
class ResourceDecision:
    current: ResourceSettings
    proposed: ResourceSettings
    reasons: tuple[str, ...]
    worker_cost_bytes: int | None

    @property
    def changed(self) -> bool:
        return self.current != self.proposed

    @property
    def requires_iterator_boundary(self) -> bool:
        return any(getattr(self.current, key) != getattr(self.proposed, key)
                   for key in ('num_workers', 'prefetch_factor', 'pin_memory', 'cuda_prefetch'))

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(changed=self.changed, requires_iterator_boundary=self.requires_iterator_boundary)
        return result


class ResourceController:
    """基于真实空闲资源和取批等待的滞回控制器，observe 无执行副作用。

    RAM 成本特别针对 Windows spawn：至少以主进程 RSS×倍率估计一个新 worker，
    同时参考已观测子进程最大 RSS。即使配置上限为8，也不等于默认创建8个进程。
    world_size 仅分配每 rank 的 CPU/RAM 扩容份额；DDP 同步由 runner 负责。
    """

    def __init__(self, initial: ResourceSettings | None = None, *,
                 limits: ResourceLimits | None = None, world_size: int = 1,
                 cuda: bool = False, clock=time.monotonic):
        self.current = initial or ResourceSettings()
        self.limits = limits or ResourceLimits()
        self.world_size = _integer(world_size, 'world_size', 1)
        if type(cuda) is not bool:
            raise ValueError('cuda 必须为布尔值')
        self.cuda = cuda
        self.pending: ResourceSettings | None = None
        self._clock = clock
        self._last_sample: float | None = None
        self._cooldown_until = 0.0
        self._up_votes = self._down_votes = 0
        self._wait_ema: float | None = None
        self._batch_bytes: int | None = None
        self._validate_settings(self.current)

    def _validate_settings(self, settings: ResourceSettings) -> None:
        """静态边界在创建/恢复时即验证，不等下一次遥测才发现坏状态。"""
        limits = self.limits
        if (settings.cpu_threads < limits.min_cpu_threads
                or (limits.max_cpu_threads is not None and settings.cpu_threads > limits.max_cpu_threads)
                or not limits.min_workers <= settings.num_workers <= limits.max_workers
                or not limits.min_prefetch_factor <= settings.prefetch_factor <= limits.max_prefetch_factor
                or settings.num_workers * settings.prefetch_factor > limits.max_inflight_batches):
            raise ValueError('资源设置超出控制器的静态边界')
        if not self.cuda and (settings.pin_memory or settings.cuda_prefetch):
            raise ValueError('CPU 执行不能启用 CUDA pinned/device 预取')

    @property
    def settings(self) -> ResourceSettings:
        return self.current

    def worker_cost_bytes(self, snapshot: ResourceSnapshot) -> int | None:
        if snapshot.process_rss_bytes is None:
            return None
        return max(self.limits.worker_memory_floor_bytes,
                   math.ceil(snapshot.process_rss_bytes * self.limits.worker_rss_multiplier),
                   math.ceil((snapshot.max_child_rss_bytes or 0) * self.limits.worker_rss_multiplier))

    def _ram_reserve(self, snapshot: ResourceSnapshot) -> int:
        return max(self.limits.min_available_ram_bytes,
                   math.ceil((snapshot.ram_total_bytes or 0) * self.limits.ram_reserve_fraction))

    def can_prefetch_cuda(self, snapshot: ResourceSnapshot, batch_bytes: int | None = None) -> bool:
        """仅允许一批 device 预取，另留比例+最小字节余量，缺显存观测则关闭。"""
        size = self._batch_bytes if batch_bytes is None else _integer(batch_bytes, 'batch_bytes', 1)
        free = snapshot.gpu_free_bytes
        if not self.cuda or size is None or free is None or not snapshot.gpu_memory_total_bytes:
            return False
        reserve = max(self.limits.gpu_reserve_bytes,
                      math.ceil(snapshot.gpu_memory_total_bytes * self.limits.gpu_reserve_fraction))
        # 两倍 batch 留给分配器舍入/交接；不意味着允许两批预取。
        return free >= reserve + 2 * size

    def _bounded(self, settings: ResourceSettings, snapshot: ResourceSnapshot) -> ResourceSettings:
        limits = self.limits
        cpu_budget = max(1, min(snapshot.logical_cpus, snapshot.physical_cpus or snapshot.logical_cpus,
                                snapshot.cpu_budget or snapshot.logical_cpus) // self.world_size)
        if limits.min_cpu_threads + limits.min_workers > cpu_budget:
            raise ValueError('当前每 rank CPU 预算无法满足配置的资源下限')
        workers = min(settings.num_workers, limits.max_workers,
                      cpu_budget - limits.min_cpu_threads,
                      limits.max_inflight_batches // limits.min_prefetch_factor)
        workers = max(limits.min_workers, workers)
        prefetch = max(limits.min_prefetch_factor,
                       min(settings.prefetch_factor, limits.max_prefetch_factor))
        if workers:
            prefetch = min(prefetch, max(1, limits.max_inflight_batches // workers))
        cost = self.worker_cost_bytes(snapshot)
        headroom = max(0, (snapshot.ram_available_bytes or 0) - self._ram_reserve(snapshot)) // self.world_size
        # 给已运行 worker 的抵扣只依据真实子进程 RSS，不能把“配置了8个”视为
        # “8份元数据已在内存中”。这同时约束启动前的大 worker 设置与在线扩容。
        additions = max(0, workers - self.current.num_workers)
        if cost is None:
            workers -= additions
        else:
            observed_cost = min(snapshot.children_rss_bytes or 0, self.current.num_workers * cost)
            workers = min(workers, (headroom + observed_cost) // cost)
        if self._batch_bytes and workers:
            # 队列预算计入 pinned 副本以及每 rank 份额；不依赖 Python 私有队列长度。
            new_worker_cost = max(0, workers - self.current.num_workers) * (cost or 0)
            queue_budget = int(max(0, headroom - new_worker_cost) * limits.queue_ram_fraction)
            queue_batch_cost = self._batch_bytes * (2 if settings.pin_memory else 1)
            capacity = queue_budget // max(1, queue_batch_cost)
            workers = min(workers, max(limits.min_workers, capacity // limits.min_prefetch_factor))
            if workers:
                prefetch = max(limits.min_prefetch_factor,
                               min(prefetch, max(1, capacity // workers)))
        workers = max(limits.min_workers, workers)
        threads = max(limits.min_cpu_threads,
                      min(settings.cpu_threads, limits.max_cpu_threads or cpu_budget, cpu_budget - workers))
        ram_ok = snapshot.ram_available_bytes is not None and headroom > 0
        return ResourceSettings(cpu_threads=threads, num_workers=workers, prefetch_factor=prefetch,
                                pin_memory=bool(settings.pin_memory and self.cuda and ram_ok),
                                cuda_prefetch=bool(settings.cuda_prefetch and ram_ok
                                                   and self.can_prefetch_cuda(snapshot)))

    def observe(self, snapshot: ResourceSnapshot, *, data_wait_seconds: float | None = None,
                step_seconds: float | None = None, batch_bytes: int | None = None) -> ResourceDecision:
        """提交一个 optimizer 区间的等待/总时长；没有测量等待时不凭低利用率盲目扩容。"""
        if (data_wait_seconds is None) != (step_seconds is None):
            raise ValueError('取批等待和总时长必须一起提供')
        ratio = None
        if step_seconds is not None:
            step = _number(step_seconds, 'step_seconds', .000000001)
            wait = _number(data_wait_seconds, 'data_wait_seconds', maximum=step)
            ratio = wait / step
        if batch_bytes is not None:
            # 保留最大已观测批量字节，避免短句批突然放松队列预算导致长句 OOM。
            self._batch_bytes = max(self._batch_bytes or 0, _integer(batch_bytes, 'batch_bytes', 1))
        current, limits = self.current, self.limits
        cost = self.worker_cost_bytes(snapshot)
        if self._last_sample is not None and snapshot.timestamp - self._last_sample < limits.sample_interval_seconds:
            return ResourceDecision(current, self.pending or current, ('sample_interval',), cost)
        self._last_sample = snapshot.timestamp
        if ratio is not None:
            self._wait_ema = ratio if self._wait_ema is None else (
                limits.smoothing * ratio + (1 - limits.smoothing) * self._wait_ema)
        ram_missing = snapshot.ram_total_bytes is None or snapshot.ram_available_bytes is None
        ram_low = not ram_missing and snapshot.ram_available_bytes < self._ram_reserve(snapshot)
        critical = not ram_missing and snapshot.ram_available_bytes < limits.min_available_ram_bytes
        cpu_high = snapshot.cpu_percent is not None and snapshot.cpu_percent >= limits.cpu_high_percent
        gpu_low_headroom = current.cuda_prefetch and not self.can_prefetch_cuda(snapshot)
        bounded = self._bounded(current, snapshot)
        forced = bounded != current
        reasons: list[str] = []
        if ram_low or cpu_high or gpu_low_headroom or forced:
            # 压力刚出现也必须撤销尚未执行的扩容，不能让旧 pending 在减载滞回期间
            # 被主线程照常应用。已有纯减载建议仍保留，直到安全提交或进一步收紧。
            if self.pending is not None and any(
                    getattr(self.pending, key) > getattr(current, key)
                    for key in ('cpu_threads', 'num_workers', 'prefetch_factor', 'pin_memory', 'cuda_prefetch')):
                self.pending = None
                reasons.append('cancel_stale_growth')
            self._up_votes = 0
            self._down_votes += 1
            if critical or forced or gpu_low_headroom or self._down_votes >= limits.stable_samples:
                proposal = bounded
                if ram_low:
                    reasons.append('ram_pressure')
                    # 缺内存时先减队列/关闭 pinned 副本，再按步减少 worker；不改训练 batch。
                    proposal = replace(proposal, pin_memory=False, cuda_prefetch=False,
                                       prefetch_factor=max(limits.min_prefetch_factor, proposal.prefetch_factor - 1),
                                       num_workers=max(limits.min_workers, proposal.num_workers - 1))
                if cpu_high:
                    reasons.append('cpu_pressure')
                    proposal = replace(proposal, cpu_threads=max(limits.min_cpu_threads, proposal.cpu_threads - 1))
                if gpu_low_headroom:
                    reasons.append('gpu_headroom_low_or_unknown')
                if forced:
                    reasons.append('hardware_or_queue_bounds')
                proposal = self._bounded(proposal, snapshot)
                self.pending = proposal if proposal != current else None
                self._down_votes = 0
            else:
                reasons.append('pressure_hysteresis')
        else:
            self._down_votes = 0
            if self.pending is not None:
                return ResourceDecision(current, self.pending, ('pending_safe_boundary',), cost)
            cpu_room = snapshot.cpu_percent is not None and snapshot.cpu_percent < limits.cpu_low_percent
            # 先看真实取批等待，GPU util 未知不能冒充空闲；CPU 训练不依赖 GPU 指标。
            wait_high = ratio is not None and self._wait_ema is not None and self._wait_ema >= limits.high_wait_fraction
            gpu_room = not self.cuda or (snapshot.gpu_utilization is not None
                                         and snapshot.gpu_utilization < limits.gpu_low_percent)
            up = cpu_room and not ram_missing and wait_high and gpu_room
            if snapshot.timestamp < self._cooldown_until:
                self._up_votes = 0
                reasons.append('cooldown')
            elif up:
                self._up_votes += 1
                if self._up_votes >= limits.stable_samples:
                    proposal = replace(current, num_workers=current.num_workers + 1,
                                       pin_memory=self.cuda,
                                       cuda_prefetch=self.can_prefetch_cuda(snapshot))
                    proposal = self._bounded(proposal, snapshot)
                    if proposal.num_workers and proposal.num_workers == current.num_workers:
                        proposal = self._bounded(replace(proposal, prefetch_factor=current.prefetch_factor + 1), snapshot)
                    if proposal == current:
                        proposal = self._bounded(replace(proposal, cpu_threads=current.cpu_threads + 1), snapshot)
                    self.pending = proposal if proposal != current else None
                    self._up_votes = 0
                    reasons.append('measured_input_wait' if self.pending else 'bounded_at_capacity')
                else:
                    reasons.append('growth_hysteresis')
            else:
                self._up_votes = 0
                reasons.append('metrics_unavailable' if ram_missing or snapshot.cpu_percent is None
                               or (self.cuda and snapshot.gpu_utilization is None) else 'no_input_bottleneck')
        return ResourceDecision(current, self.pending or current, tuple(reasons), cost)

    def apply_pending(self, *, at_iterator_boundary: bool = False) -> ResourceSettings:
        """在旧 worker 与 GPU stream 均已排空后，由主线程明确提交设置。

        有读取/预取变更时，非安全边界调用不做任何变更。恢复状态后即便没有 pending，
        本函数也会重新应用当前 torch 线程数；它不调用一次性 interop 设置。
        """
        if type(at_iterator_boundary) is not bool:
            raise ValueError('at_iterator_boundary 必须为布尔值')
        target = self.pending or self.current
        loader_changed = any(getattr(target, key) != getattr(self.current, key)
                             for key in ('num_workers', 'prefetch_factor', 'pin_memory', 'cuda_prefetch'))
        if loader_changed and not at_iterator_boundary:
            return self.current
        import torch
        if torch.get_num_threads() != target.cpu_threads:
            torch.set_num_threads(target.cpu_threads)
        if self.pending is not None:
            self.current = target
            self.pending = None
            self._cooldown_until = max(self._clock(), self._last_sample or 0) + self.limits.cooldown_seconds
            self._up_votes = self._down_votes = 0
        return self.current

    def state_dict(self) -> dict[str, Any]:
        """保存剩余冷却时长，不把跨进程无意义的旧 monotonic 绝对时刻塞入 checkpoint。"""
        now = max(self._clock(), self._last_sample or 0)
        return {'format': STATE_FORMAT, 'limits': asdict(self.limits), 'world_size': self.world_size,
                'cuda': self.cuda, 'current': asdict(self.current),
                'pending': asdict(self.pending) if self.pending else None,
                'up_votes': self._up_votes, 'down_votes': self._down_votes,
                'wait_ema': self._wait_ema, 'batch_bytes': self._batch_bytes,
                'cooldown_remaining_seconds': max(0.0, self._cooldown_until - now)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """完整验证后原子替换控制状态；不改变 torch 或任一存活 iterator。"""
        if set(state) != set(self.state_dict()) or state.get('format') != STATE_FORMAT:
            raise ValueError('资源状态格式/字段不匹配')
        if (state['limits'] != asdict(self.limits) or state['world_size'] != self.world_size
                or type(state['world_size']) is not int or state['cuda'] is not self.cuda):
            raise ValueError('资源恢复的 limits/world_size/cuda 与当前执行合同不同')
        current = ResourceSettings(**state['current'])
        pending = ResourceSettings(**state['pending']) if state['pending'] is not None else None
        self._validate_settings(current)
        if pending is not None:
            self._validate_settings(pending)
        up = _integer(state['up_votes'], 'up_votes')
        down = _integer(state['down_votes'], 'down_votes')
        if up >= self.limits.stable_samples or down >= self.limits.stable_samples:
            raise ValueError('资源滞回计数越界')
        wait = state['wait_ema']
        if wait is not None:
            _number(wait, 'wait_ema', maximum=1)
        size = state['batch_bytes']
        if size is not None:
            _integer(size, 'batch_bytes', 1)
        cooldown = _number(state['cooldown_remaining_seconds'], 'cooldown_remaining_seconds',
                           maximum=self.limits.cooldown_seconds)
        self.current, self.pending = current, pending
        self._up_votes, self._down_votes, self._wait_ema, self._batch_bytes = up, down, wait, size
        self._last_sample = None
        self._cooldown_until = self._clock() + cooldown
