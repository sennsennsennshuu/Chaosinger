"""训练微步的指标、曝光量和有限性检查；成功路径只回传一个 CPU 向量。

本模块不依赖 runner，也不执行 backward、unscale、裁剪或 optimizer.step。
调用方在 backward 后调用 collect；累积的最后一个微步必须先 unscale，
其他微步直接检查仍带 loss scale 的梯度。验证阶段继续使用 runner._metric_values。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from numbers import Integral
from typing import Any

import torch
import torch.distributed as dist


_COUNT_NAMES = ('records', 'frames', 'microbatches')
_BASE_COUNT_NAMES = ('speaker_base_records', 'speaker_interpolation_records')
_MAX_EXACT_INTEGER = 2 ** 53 - 1


class TrainingStepStatistics:
    """先检查静态结构，再在反向完成后合并读取本微步的全部统计。

    parameters 是带原始名字的参数序列，例如 model.named_parameters()；构造时
    仅保存参数引用，不捕获当时的 grad。device 为指标归约设备。distributed 可为
    项目的 DistributedContext、bool 或 None；启用时使用已有默认进程组。

    各 rank 必须以相同的指标名、参数名和 active_ranks 调用本接口，且每个微步
    均调用一次（包括 inactive 占位）。这是与 DDP 模型相同的通信结构约定。
    数值错误先归约再抛出，任何 rank 的非有限值都会让所有 rank 同时失败。
    """

    def __init__(self, total: torch.Tensor, metrics: dict[str, torch.Tensor],
                 parameters: Iterable[tuple[str, torch.Tensor]], *, device: Any,
                 distributed: Any, active: bool = True, active_ranks: int = 1):
        # 这里只检查 Python/张量元数据，绝不调用 item/bool/cpu 或有限性归约。
        if not isinstance(total, torch.Tensor) or total.ndim != 0:
            raise FloatingPointError('NativeObjective.total 必须是标量 Tensor')
        if not total.requires_grad:
            raise RuntimeError('NativeObjective.total 没有反向计算图')
        if not isinstance(metrics, dict):
            raise TypeError('NativeObjective.metrics 必须是 dict')
        for name, value in metrics.items():
            if (not isinstance(name, str) or not isinstance(value, torch.Tensor)
                    or value.ndim != 0 or value.requires_grad or value.grad_fn is not None):
                raise TypeError(f'metrics.{name} 必须是 detach 后的标量 Tensor')
        if 'runner_total' in metrics:
            raise ValueError('metrics.runner_total 是总 loss 的保留名称')
        values = tuple(parameters)
        seen: set[str] = set()
        for name, parameter in values:
            if not isinstance(name, str) or not isinstance(parameter, torch.Tensor):
                raise TypeError('parameters 必须提供 (原参数名, Tensor)')
            if name in seen:
                raise ValueError(f'参数名重复：{name}')
            seen.add(name)
        if type(active) is not bool:
            raise TypeError('active 必须是 bool')
        if isinstance(active_ranks, bool) or not isinstance(active_ranks, Integral) or active_ranks < 1:
            raise ValueError('active_ranks 必须是正整数')
        if any(value.is_complex() or value.layout != torch.strided
               for value in (*metrics.values(), total)):
            raise TypeError('total/metrics 必须是实数 dense 标量 Tensor')
        self.total = total
        # 固定字段和顺序，防止调用方修改 dict 导致各 rank 的通信长度变化。
        self.metrics = dict(metrics)
        self.parameters = values
        self.device = torch.device(device)
        if self.device.type == total.device.type and self.device.index is None:
            self.device = total.device
        # CPU 常量可上传至统计设备；拒绝隐含的逐指标 GPU -> CPU 读取。
        if any(value.device != self.device and value.device.type != 'cpu'
               for value in (*metrics.values(), total)):
            raise ValueError('GPU total/metrics 必须与统计 device 一致，禁止提前回传 CPU')
        self.distributed = distributed
        self.active = active
        self.active_ranks = int(active_ranks)
        self._distributed = bool(getattr(distributed, 'active', distributed))
        self._collected = False

    @staticmethod
    def _counts(counts: Sequence[int] | Mapping[str, int] | None) -> list[int]:
        """只接受 CPU 已计算的整数；拒绝 Tensor，防止偷偷引入设备同步。"""
        if counts is None:
            return [0, 0, 0]
        if isinstance(counts, Mapping):
            if set(counts) != set(_COUNT_NAMES):
                raise ValueError('counts 必须包含 records/frames/microbatches')
            values = [counts[name] for name in _COUNT_NAMES]
        else:
            values = list(counts)
        if len(values) != len(_COUNT_NAMES):
            raise ValueError('counts 必须为 [records, frames, microbatches]')
        if any(isinstance(value, bool) or not isinstance(value, Integral)
               or not 0 <= value <= _MAX_EXACT_INTEGER for value in values):
            raise ValueError('counts 必须是 [0, 2**53-1] 内的 CPU 整数')
        return [int(value) for value in values]

    def collect(self, *, counts: Sequence[int] | Mapping[str, int] | None = None,
                extra_counts: Mapping[str, int] | None = None
                ) -> tuple[dict[str, float], dict[str, int]]:
        """反向后检查当前梯度并返回 (numbers, exposure)，不得在 step 后调用。

        numbers 保留所有原指标并增加 runner_total。DDP 对 active rank 求均值；
        exposure 是所有 active rank 的计数之和。inactive 的值/计数不参与统计，
        但它的非有限 loss、指标或梯度仍会导致全体失败。

        成功路径仅一次 packed.cpu().tolist()；逐参数只在设备上生成布尔标志。
        仅输入结构出错时额外交换错误文字，数值错误无需第二次回传或通信。
        """
        if self._collected:
            raise RuntimeError('同一 TrainingStepStatistics 只能 collect 一次')
        self._collected = True
        if self._distributed and (not dist.is_available() or not dist.is_initialized()):
            raise RuntimeError('distributed 已启用，但默认进程组尚未初始化')

        local_errors: list[str] = []
        # 新底模曝光共用原来的归约和唯一CPU回传；关闭时向量布局逐位保持。
        count_names = _COUNT_NAMES + (_BASE_COUNT_NAMES if extra_counts is not None else ())
        try:
            local_counts = self._counts(counts)
            if extra_counts is not None:
                if not isinstance(extra_counts, Mapping) or set(extra_counts) != set(_BASE_COUNT_NAMES):
                    raise ValueError('底模曝光必须提供两个完整的CPU整数计数')
                extras = [extra_counts[name] for name in _BASE_COUNT_NAMES]
                if any(isinstance(value, bool) or not isinstance(value, Integral)
                       or not 0 <= value <= _MAX_EXACT_INTEGER for value in extras):
                    raise ValueError('底模曝光必须是float64可精确表示的非负CPU整数')
                if sum(extras) > local_counts[0]:
                    raise ValueError('中立与中间身份曝光不能超过本批真实句数')
                local_counts.extend(int(value) for value in extras)
        except (TypeError, ValueError) as error:
            # 不在某个 rank 提前退出：其余 rank 必须走完相同的 all_reduce。
            local_errors.append(str(error))
            local_counts = [0] * len(count_names)
        if not self.active:
            local_counts = [0] * len(count_names)

        # 分布式字段排序与旧 average_metrics 保持一致；返回仍保留原 dict 顺序。
        metric_names = sorted(self.metrics)
        names = [*metric_names, 'runner_total']
        parameter_items = sorted(self.parameters, key=lambda item: item[0])
        with torch.no_grad():
            scalar_values = [*(self.metrics[name] for name in metric_names), self.total]
            first_scalar = scalar_values[0]
            if all(value.dtype == first_scalar.dtype and value.device == first_scalar.device
                   for value in scalar_values):
                # 同设备、同精度的 stack 仅复制数值，不发生类型提升。先合并再统一
                # 转 float64，与逐标量转换逐位一致，避免每项单独分配/启动转换。
                scalars = torch.stack([value.detach() for value in scalar_values]).to(
                    device=self.device, dtype=torch.float64)
            else:
                # 同dtype先stack再整组转float64，避免几十个指标逐标量启动转换。
                # 各组转换后才按原顺序重排，整数/float64从未先降成float32。
                groups = {}
                for index, value in enumerate(scalar_values):
                    groups.setdefault((value.device, value.dtype), []).append((index, value))
                pieces, positions = [], []
                for entries in groups.values():
                    pieces.append(torch.stack([value.detach() for _, value in entries]).to(
                        device=self.device, dtype=torch.float64))
                    positions.extend(index for index, _ in entries)
                restore = [0] * len(positions)
                for index, position in enumerate(positions):
                    restore[position] = index
                order = torch.tensor(restore, device=self.device, dtype=torch.long)
                scalars = torch.cat(pieces).index_select(0, order)
            bad_scalars = (~torch.isfinite(scalars)).to(dtype=torch.float64)
            # inactive 的值不进入指标和；其错误仍由 bad_scalars 传播。
            metric_sums = scalars if self.active else torch.zeros_like(scalars)
            from training.finite_checks import finite_tensor_flags
            finite_gradients: list[torch.Tensor] = []
            gradient_checks = []
            gradient_positions = []
            finite_placeholder = None
            has_gradient = False
            for name, parameter in parameter_items:
                gradient = parameter.grad
                if gradient is not None:
                    has_gradient = True
                    if gradient.device != self.device:
                        local_errors.append(f'梯度 {name} 的 device 必须与统计 device 一致')
                    elif gradient.layout != torch.strided:
                        local_errors.append(f'梯度 {name} 必须为优化器支持的 dense Tensor')
                    else:
                        # isfinite/all 的归约方式完全保持。布尔标志先合并，之后
                        # 统一取反及转换，避免每个参数各自生成一个 float64 标量。
                        gradient_positions.append(len(finite_gradients))
                        gradient_checks.append(gradient.detach())
                        finite_gradients.append(None)
                        continue
                # 无梯度或结构错误沿用数值错误位为 0 的语义；结构错误另外上报。
                # 所有占位共享一个只读 true 标量，避免条件分支逐项分配常量。
                if finite_placeholder is None:
                    finite_placeholder = torch.ones((), device=self.device, dtype=torch.bool)
                finite_gradients.append(finite_placeholder)
            for position, flag in zip(gradient_positions, finite_tensor_flags(gradient_checks), strict=True):
                finite_gradients[position] = flag
            if not has_gradient:
                local_errors.append('反向结束但没有任何参数梯度')
            gradient_flags = ((~torch.stack(finite_gradients)).to(dtype=torch.float64) if finite_gradients
                              else torch.empty(0, device=self.device, dtype=torch.float64))
            metadata = torch.tensor([*local_counts, int(self.active), int(bool(local_errors))],
                                    device=self.device, dtype=torch.float64)
            packed = torch.cat((metric_sums, bad_scalars, gradient_flags, metadata))
            if self._distributed:
                # 指标、逐项错误位与计数共同 SUM；检查顺序在所有 rank 上一致。
                dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            values = packed.cpu().tolist()

        size = len(names)
        scalar_flags = values[size:2 * size]
        gradient_flags_cpu = values[2 * size:2 * size + len(parameter_items)]
        count_values = values[-(len(count_names) + 2):-2]
        observed_active, structure_errors = values[-2:]
        errors = [f'metrics.{name} 出现非有限值'
                  for name, flag in zip(names, scalar_flags, strict=True) if flag]
        errors.extend(f'梯度 {name} 出现非有限值' for (name, _), flag in
                      zip(parameter_items, gradient_flags_cpu, strict=True) if flag)
        if structure_errors:
            if self._distributed:
                # 只有错误路径才交换文字；所有 rank 已看到同一个错误总数。
                messages: list[Any] = [None] * dist.get_world_size()
                dist.all_gather_object(messages, local_errors)
                errors.extend(f'rank {rank}: {message}' for rank, messages_at_rank in
                              enumerate(messages) for message in messages_at_rank)
            else:
                errors.extend(local_errors)
        if self._distributed and observed_active != self.active_ranks:
            errors.append(f'active_ranks={self.active_ranks} 与实际 active rank 数 '
                          f'{int(observed_active)} 不一致')
        if any(not math.isfinite(value) or value < 0 or value > _MAX_EXACT_INTEGER
               or not value.is_integer() for value in count_values):
            errors.append('归约后的曝光计数超出 float64 精确整数范围')
        if errors:
            raise FloatingPointError('; '.join(errors))
        metric_values = values[:size]
        overflowed = [f'metrics.{name} all_reduce 求和后出现非有限值'
                      for name, value in zip(names, metric_values, strict=True)
                      if not math.isfinite(value)]
        if overflowed:
            raise FloatingPointError('; '.join(overflowed))
        denominator = self.active_ranks if self._distributed else 1
        reduced = dict(zip(names, (value / denominator for value in metric_values), strict=True))
        numbers = {name: reduced[name] for name in self.metrics}
        numbers['runner_total'] = reduced['runner_total']
        exposure = dict(zip(count_names, (int(value) for value in count_values), strict=True))
        return numbers, exposure

    # 对希望明确标注调用阶段的 runner，提供完全相同的接口。
    after_backward = collect
