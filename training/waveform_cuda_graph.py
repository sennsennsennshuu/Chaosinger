"""冻结 PCNSF 局部源参数 VJP 的隔离 CUDA Graph 候选，默认不接入训练。

只复用原 _render_terms/_source_group，不改变算子、精度、完整句长与分母。
每个条目使用独立 graph 私有池；不跨条目共享池，避免任意命中顺序造成
内存别名。重放结果和数值判定立即复制，不能由下次 replay 覆盖。
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import threading

import torch

from training.waveform_batches import _member_selection, _render_terms, _select, _source_group


class _Checks:
    """兼容 PCNSF 原检查接口；只在设备上收集，保留原错误顺序和消息。"""

    def __init__(self):
        self.pending = []

    def add(self, condition, error_type, message):
        self.pending.append((condition.detach(), error_type, message))


@contextmanager
def _collect(vocoder):
    previous = getattr(vocoder, '_numeric_check_batch', None)
    checks = _Checks()
    vocoder._numeric_check_batch = checks
    try:
        yield checks
    finally:
        vocoder._numeric_check_batch = previous


@dataclass
class _Entry:
    graph: object
    buffers: tuple
    loss: torch.Tensor
    gradient: torch.Tensor
    checks: tuple
    bytes: int
    stream: object


class SourceGroupCUDAGraphCache:
    """显式创建后才启用的小型 LRU；CPU/噪声/显存不足保留原执行路径。

缓存只服务一个设备、一个调用线程。默认同形状出现三次才捕获，限制
条目数、候选形状账本和额外保留显存。创建失败保留原因并禁用该形状；
真正的数值错误原样抛出，绝不伪装成不支持后继续提交更新。
"""

    def __init__(self, *, max_entries=2, max_bytes=512 * 1024**2,
                 reserve_bytes=1024**3, min_hits=3):
        for name, value in (('max_entries', max_entries), ('max_bytes', max_bytes),
                            ('reserve_bytes', reserve_bytes), ('min_hits', min_hits)):
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} 必须为正整数')
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.reserve_bytes, self.min_hits = reserve_bytes, min_hits
        self.entries, self.hits, self.disabled = OrderedDict(), OrderedDict(), OrderedDict()
        self.stats = {'captures': 0, 'replays': 0, 'fallbacks': 0, 'evictions': 0}
        self.last_failure = None
        self._thread = threading.get_ident()
        self._device = None

    def _fallback(self, args, offload):
        self.stats['fallbacks'] += 1
        return _source_group(*args, offload=offload)

    @staticmethod
    def _bounded_put(mapping, key, value):
        mapping[key] = value
        mapping.move_to_end(key)
        while len(mapping) > 64:
            mapping.popitem(last=False)

    def close(self):
        """仅同步本候选的设备，不向进程发信号；释放图及其独立私有池。"""
        if self.entries:
            torch.cuda.synchronize(self._device)
        for entry in self.entries.values():
            entry.graph.reset()
        self.entries.clear()

    def _evict(self):
        torch.cuda.synchronize(self._device)
        _, entry = self.entries.popitem(last=False)
        entry.graph.reset()
        self.stats['evictions'] += 1

    @staticmethod
    def _evaluate(runner, buffers, count):
        parameters, mel, f0, voiced, mask, reference = buffers
        with torch.enable_grad(), torch.autocast(device_type='cuda', enabled=False):
            with _collect(runner.training_vocoder) as checks:
                terms = _render_terms(runner, parameters, mel, f0, voiced, mask, reference)
                loss = terms.sum() / count
                gradient, = torch.autograd.grad(loss, parameters, create_graph=False)
        return loss.detach(), gradient.detach(), tuple(checks.pending)

    def _build(self, runner, inputs, count):
        """旁流预热实际前后向，然后捕获原算子；不改 cuDNN/TF32 设置。"""
        buffers = tuple(value.detach().clone() for value in inputs)
        buffers[0].requires_grad_(True)
        current = torch.cuda.current_stream(inputs[0].device)
        stream = torch.cuda.Stream(device=inputs[0].device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._evaluate(runner, buffers, count)
        current.wait_stream(stream)
        torch.cuda.synchronize(inputs[0].device)
        before = torch.cuda.memory_reserved(inputs[0].device)
        graph = torch.cuda.CUDAGraph()
        # 不传共享 pool：不同形状可任意 LRU 命中，不能假设固定重放顺序。
        with torch.cuda.graph(graph, stream=stream):
            loss, gradient, checks = self._evaluate(runner, buffers, count)
        current.wait_stream(stream)
        torch.cuda.synchronize(inputs[0].device)
        retained = max(0, torch.cuda.memory_reserved(inputs[0].device) - before)
        retained += sum(value.numel() * value.element_size() for value in buffers)
        return _Entry(graph, buffers, loss, gradient, checks, retained, stream)

    def run(self, runner, parameters, mel, f0, voiced, mask, reference,
            frames, members, count, *, offload=False):
        """与原 _source_group 同签名，返回脱离图的标量和局部 VJP。"""
        args = (runner, parameters, mel, f0, voiced, mask, reference, frames, members, count)
        vocoder = runner.training_vocoder
        generator = getattr(vocoder, 'generator', None)
        if (parameters.device.type != 'cuda' or offload
                or threading.get_ident() != self._thread
                or getattr(generator, 'noise_sigma', None) not in (None, 0, 0.)
                or not callable(getattr(vocoder, 'defer_numeric_checks', None))
                or getattr(runner.config.loss, 'waveform_gradient_mode', 'full') != 'source_only'
                or any(p.requires_grad for p in vocoder.parameters())):
            return self._fallback(args, offload)
        if self._device is None:
            self._device = parameters.device
        if parameters.device != self._device or torch.cuda.is_current_stream_capturing():
            return self._fallback(args, offload)
        selection = _member_selection(members, parameters.device)
        hop = runner.config.audio['hop_size']
        inputs = tuple(_select(value, selection, frames if i != 5 else frames * hop)
                       for i, value in enumerate((parameters, mel, f0, voiced, mask, reference)))
        signature = tuple((tuple(v.shape), v.dtype, v.device) for v in inputs)
        frozen = tuple((id(p), p._version) for p in vocoder.parameters())
        key = (id(vocoder), id(runner.model.wave_source), count, signature, frozen)
        if key in self.disabled:
            return self._fallback(args, offload)
        if key not in self.entries:
            seen = self.hits.get(key, 0) + 1
            self._bounded_put(self.hits, key, seen)
            if seen < self.min_hits:
                return self._fallback(args, offload)
            if torch.cuda.mem_get_info(self._device)[0] < self.reserve_bytes + self.max_bytes:
                return self._fallback(args, offload)
            while len(self.entries) >= self.max_entries:
                self._evict()
            cpu_rng = torch.get_rng_state().clone()
            cuda_rng = torch.cuda.get_rng_state(self._device).clone()
            try:
                entry = self._build(runner, inputs, count)
                rng_equal = (torch.equal(cpu_rng, torch.get_rng_state())
                             and torch.equal(cuda_rng, torch.cuda.get_rng_state(self._device)))
                if not rng_equal:
                    entry.graph.reset()
                    raise RuntimeError('局部捕获意外改变 RNG，候选形状停用')
                if entry.bytes > self.max_bytes:
                    entry.graph.reset()
                    raise RuntimeError('捕获私有池超过候选显存上限')
                while self.entries and sum(v.bytes for v in self.entries.values()) + entry.bytes > self.max_bytes:
                    self._evict()
                self.entries[key] = entry
                self.stats['captures'] += 1
            except (RuntimeError, torch.OutOfMemoryError) as error:
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(cuda_rng, self._device)
                self.last_failure = f'{type(error).__name__}: {error}'
                self._bounded_put(self.disabled, key, self.last_failure)
                return self._fallback(args, offload)
        entry = self.entries[key]
        self.entries.move_to_end(key)
        # 每一次都复制全部实际输入，不能把首次录音/源参数永久锁进图。
        with torch.no_grad():
            for target, source in zip(entry.buffers, inputs, strict=True):
                target.copy_(source)
        entry.graph.replay()
        self.stats['replays'] += 1
        # stack 分配新存储，pending 持有的是本次重放快照；后次重放不能改写。
        flags = torch.stack([item[0] for item in entry.checks])
        parent = getattr(vocoder, '_numeric_check_batch', None)
        if parent is None:
            values = flags.cpu().tolist()
            for passed, (_, error_type, message) in zip(values, entry.checks, strict=True):
                if not passed:
                    raise error_type(message)
        else:
            for flag, (_, error_type, message) in zip(flags.unbind(), entry.checks, strict=True):
                parent.add(flag, error_type, message)
        # loss/VJP 也必须是独立存储，允许消费者在后续 replay 后才读取。
        return entry.loss.clone(), entry.gradient.clone()
