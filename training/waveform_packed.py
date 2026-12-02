"""不同真实句长的完整波形工作集：逐层边界保护由精确 PC-NSF 执行器负责。

本模块是尚待真实 GPU 验收的执行候选。不会自行启用或改变任何配置。
每句仍完整重建、三档 STFT、逐句等权，source_only 的局部 VJP 仍真实
计算。只有明确无随机激励、revision=2 的冻结声码器可以进入此路径。
"""
from __future__ import annotations

from collections import deque

import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable

from modules.neural.source_filter import waveform_objective


def packed_groups(lengths, *, max_size=8, max_frames=8192):
    """按句长稳定排序，仅减少补齐；上限决定工作集，不改变主批次和曝光。"""
    if not lengths or any(type(value) is not int or value < 1 for value in lengths):
        raise ValueError('完整乐句长度须为正整数')
    if type(max_size) is not int or max_size < 1 or type(max_frames) is not int or max_frames < 1:
        raise ValueError('波形工作集预算须为正整数')
    group = []
    for index in sorted(range(len(lengths)), key=lambda i: (lengths[i], i)):
        frames = lengths[index]
        # 极短序列在卷积近零拐点的 VJP 对批形敏感，已有真实反例。它们沿用
        # 原逐句执行，绝不靠放宽梯度门槛准入；真实长句仍合并完整计算。
        if frames < 16:
            if group:
                yield group
                group = []
            yield [index]
            continue
        if group and (len(group) >= max_size or frames * (len(group) + 1) > max_frames):
            yield group
            group = []
        group.append(index)
    if group:
        yield group


def _repeat_tail(tensor, lengths):
    """复制每句末帧用于旧扫频/系数插值，梯度真实汇回原末帧。

    批处理不能让短句最后一帧向补齐零值扫频，也不能让系数线性掉到零。
    只改变局部计算的无效尾部；声码器每层仍截住原卷积边界。
    """
    sizes = torch.tensor(lengths, device=tensor.device, dtype=torch.long)
    positions = torch.arange(tensor.shape[1], device=tensor.device)[None, :]
    index = torch.minimum(positions, sizes[:, None] - 1)
    while index.ndim < tensor.ndim:
        index = index.unsqueeze(-1)
    return tensor.gather(1, index.expand(*tensor.shape))


def render_packed(runner, parameters, mel, f0, voiced, mask, lengths):
    """重用原相位及声门数学，只把卷积执行替换为长度感知的冻结批处理。"""
    import math
    from modules.vocoders.pc_nsf_packed import frozen_packed_forward

    generator = runner.training_vocoder.generator
    source_filter = runner.model.wave_source
    if source_filter.revision != 2 or not generator.mini_nsf or generator.noise_sigma not in (None, 0, 0.):
        raise ValueError('精确不同长路径仅适用于无随机激励的冻结MiniNSF revision2')
    original_frames = mel.shape[1]
    # 只对局部卷积工作区补至32帧档位，减少每个真实句长都重建cuDNN计划。
    # 每层仍按lengths清零，音频返回前裁回原区间；这不是裁句，也不触碰
    # Transformer上下文。外扩条件复制真实末帧，不能改变原末帧扫频。
    padded_frames = ((original_frames + 31) // 32) * 32
    if padded_frames != original_frames:
        extra = padded_frames - original_frames
        parameters = F.pad(parameters, (0, 0, 0, extra))
        mel = F.pad(mel, (0, 0, 0, extra))
        f0, voiced, mask = (F.pad(value, (0, extra)) for value in (f0, voiced, mask))
    repeated_f0 = _repeat_tail(f0, lengths)
    phase = generator.source_phase(repeated_f0)
    carrier = torch.sin(2. * math.pi * phase).to(f0.dtype)
    residual = source_filter.render_residual(_repeat_tail(parameters, lengths), repeated_f0,
        _repeat_tail(voiced, lengths), _repeat_tail(mask, lengths), phase,
        source_hop=generator.upp, source_sample_rate=generator.source_sr)
    source = carrier + residual[:, None, :].to(carrier.dtype)
    # 真正进入候选必须由独立测量入口显式授权。记录执行次数，禁止把默认
    # eager 回退的数值通过或计时误报成变长批处理已通过。
    stats = getattr(runner, '_packed_waveform_stats', None)
    if stats is None:
        stats = runner._packed_waveform_stats = {}
    shapes = stats.setdefault('convolution_shapes', {})
    key = f'{len(lengths)}x{padded_frames}'
    shapes[key] = shapes.get(key, 0) + 1
    audio = frozen_packed_forward(runner.training_vocoder, mel, f0, source, lengths,
        allow_unverified=getattr(runner, '_packed_waveform_research', False), stats=stats,
        compact_vjp=getattr(runner, '_packed_waveform_compact_vjp', False))
    return audio[:, :original_frames * runner.config.audio['hop_size']]


def _one_group(runner, parameters, mel, f0, voiced, mask, reference, members, lengths, count):
    from training.waveform_batches import _member_selection, _select, _source_group
    frames = max(lengths[index] for index in members)
    local_lengths = tuple(lengths[index] for index in members)
    index = _member_selection(members, parameters.device)
    hop = runner.config.audio['hop_size']
    if len(members) == 1:
        # 单句不需要重写任何卷积边界，直接复用已验证的生产局部 VJP。
        value, gradient = _source_group(runner, parameters, mel, f0, voiced, mask,
                                        reference, frames, members, count)
        stats = getattr(runner, '_packed_waveform_stats', None)
        if stats is None:
            stats = runner._packed_waveform_stats = {}
        stats['eager_sentences'] = stats.get('eager_sentences', 0) + 1
        return value, gradient, frames
    # cuDNN 的 TF32 卷积会因批形改变算法而放大波形/VJP差异。此局部前向
    # 和真实VJP均使用FP32卷积；不影响外层Transformer的BF16训练。
    with torch.enable_grad(), torch.autocast(device_type=mel.device.type, enabled=False), \
            torch.backends.cudnn.flags(allow_tf32=getattr(runner, '_packed_waveform_allow_tf32', False)):
        leaf = _select(parameters, index, frames).detach().requires_grad_(True)
        selected_mask = _select(mask, index, frames)
        sound = render_packed(runner, leaf, _select(mel, index, frames), _select(f0, index, frames),
                              _select(voiced, index, frames), selected_mask, local_lengths)
        terms = waveform_objective(sound, _select(reference, index, frames * hop),
                                   selected_mask, hop, reduction='none')
        value = terms.sum() / count
        gradient, = torch.autograd.grad(value, leaf, create_graph=False)
    return value.detach(), gradient.detach(), frames


def _try_group(*args):
    try:
        return _one_group(*args)
    except torch.OutOfMemoryError:
        if args[1].device.type != 'cuda':
            raise
        return None


class _PackedSourceOnly(torch.autograd.Function):
    """逐工作集释放真实声码器图，外层只保存八维局部梯度。"""

    @staticmethod
    def forward(ctx, parameters, mel, f0, voiced, mask, reference, runner, lengths):
        from training.waveform_batches import (_member_selection, _source_group,
                                               _record_memory_recovery)

        settings = runner.config.training
        queue = deque(packed_groups(lengths, max_size=settings.waveform_batch_size,
                                    max_frames=settings.waveform_batch_frames))
        gradients = torch.zeros_like(parameters)
        total = parameters.new_zeros((), dtype=torch.float32)
        groups = 0
        while queue:
            members = queue.popleft()
            frames = max(lengths[index] for index in members)
            capacity = getattr(runner, '_packed_waveform_capacity_frames', settings.waveform_batch_frames)
            if len(members) > 1 and frames * len(members) > capacity:
                half = max(1, len(members) // 2)
                queue.extendleft(reversed([members[:half], members[half:]]))
                continue
            result = _try_group(runner, parameters, mel, f0, voiced, mask, reference,
                                members, lengths, parameters.shape[0])
            if result is None:
                torch.cuda.empty_cache()
                if len(members) > 1:
                    runner._packed_waveform_capacity_frames = max(frames, frames * (len(members) // 2))
                    queue.appendleft(members)
                    _record_memory_recovery(runner, frames=frames, members=members, action='split')
                    continue
                # 单句与旧路径完全相同的激活暂存降级，不截断录音或丢监督。
                value, gradient = _source_group(runner, parameters, mel, f0, voiced, mask, reference,
                    frames, members, parameters.shape[0], offload=True)
                result = value, gradient, frames
                _record_memory_recovery(runner, frames=frames, members=members, action='offload')
            value, gradient, frames = result
            index = _member_selection(members, parameters.device)
            if isinstance(index, slice):
                gradients[index, :frames].copy_(gradient)
            else:
                gradients[:, :frames].index_copy_(0, index, gradient)
            total.add_(value)
            groups += 1
            del result, value, gradient
        runner._packed_waveform_last_groups = groups
        ctx.save_for_backward(gradients)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        gradient, = ctx.saved_tensors
        return gradient * upstream, None, None, None, None, None, None, None


def packed_source_objective(runner, parameters, mel, f0, voiced, mask, reference, lengths):
    """由原入口在相同数值检查作用域内调用；默认尚未接入正式训练。"""
    return _PackedSourceOnly.apply(parameters, mel, f0, voiced, mask, reference, runner, tuple(lengths))
