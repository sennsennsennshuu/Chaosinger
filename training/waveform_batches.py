"""完整录音的同长声门校准批处理；不改变主声学批次的曝光范围。

source_only 在前向逐工作集计算对八维声门参数的真实一阶梯度，随后释放
声码器和 STFT 图；外层 backward 仅经过重新计算的声门头。该路径不支持
二阶导数。full 保留普通 autograd，兼容旧配置的全链路反传。
"""
from __future__ import annotations

from collections import deque
from contextlib import nullcontext

import torch
from torch.autograd.function import once_differentiable

from modules.neural.acoustic_waveform import render_acoustic_waveform
from modules.neural.source_filter import waveform_objective


def waveform_batches(lengths, batch_size=8, batch_frames=8192):
    """稳定按真实帧数分桶；预算只决定整句组批，不裁切、不丢弃录音。

    不混合不同长度，因此卷积边界、末帧扫频与系数插值直接沿用逐句语义。
    单句超过预算时独立完整运行；预算不是切片长度或严格的内存上限。
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('waveform_batch_size 必须为正整数')
    if isinstance(batch_frames, bool) or not isinstance(batch_frames, int) or batch_frames < 1:
        raise ValueError('waveform_batch_frames 必须为正整数')
    buckets = {}
    for index, frames in enumerate(lengths):
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
            raise ValueError('波形目标的真实帧数必须为正整数')
        buckets.setdefault(frames, []).append(index)
    for frames, indices in buckets.items():
        capacity = min(batch_size, max(1, batch_frames // frames))
        for start in range(0, len(indices), capacity):
            yield frames, indices[start:start + capacity]


def _render_terms(runner, parameters, mel, f0, voiced, mask, reference):
    """同长工作集只调用一次声码器，三个分辨率各调用一对批量 STFT。"""
    rendered = render_acoustic_waveform(runner.training_vocoder, runner.model.wave_source,
        parameters, mel, f0, voiced, mask)
    return waveform_objective(rendered, reference, mask,
                              runner.config.audio['hop_size'], reduction='none')


def _member_selection(members, device):
    """连续原成员用基本切片；不连续成员沿用原有 gather/scatter 索引。

    工作集顺序由 waveform_batches 保证。这里不重排、不合并不同长度，
    单句也保留 batch 维；切片不会创建 CUDA 索引或复制完整句子张量。
    """
    if not members:
        raise ValueError('波形工作集成员不能为空')
    start = members[0]
    if start >= 0 and all(index == start + offset for offset, index in enumerate(members)):
        return slice(start, start + len(members))
    return torch.tensor(members, device=device, dtype=torch.long)


def _select(tensor, indices, frames):
    """基本切片保留零拷贝 view；有空洞的原成员仍按原顺序 index_select。"""
    if isinstance(indices, slice):
        return tensor[indices, :frames]
    return tensor[:, :frames].index_select(0, indices)


def _source_group(runner, parameters, mel, f0, voiced, mask, reference,
                  frames, members, count, *, offload=False):
    """一个工作集的局部 VJP；退出后不把声码器计算图留给调用者。

    内存降级只搬运 autograd 保存的激活，不更换算子、精度、监督范围或
    损失分母。局部叶子与外层声学图分离，失败时没有参数 .grad 被写入。
    """
    indices = _member_selection(members, parameters.device)
    hop = runner.config.audio['hop_size']
    saved = torch.autograd.graph.save_on_cpu(pin_memory=True) if offload else nullcontext()
    # 冻结权重的输入VJP不依赖前向输入数值；以原ATen卷积反向保留真实
    # 梯度，仅减少保存的激活。架构未知/存在实例覆写时保留原路径，不将
    # 研发中的packed/JIT候选自动接入。调用方可显式关闭用于独立基线对照。
    execution = nullcontext()
    if getattr(runner, 'compact_waveform_vjp', True):
        from modules.vocoders.pc_nsf import PCNSFHiFiGAN
        if type(runner.training_vocoder) is PCNSFHiFiGAN:
            generator = runner.training_vocoder.generator
            if not any('forward' in layer.__dict__ for layer in generator.modules()):
                from modules.vocoders.pc_nsf_frozen_vjp import frozen_conv_context
                execution = frozen_conv_context(generator)
    with torch.enable_grad(), torch.autocast(device_type=mel.device.type, enabled=False), saved, execution:
        local = _select(parameters, indices, frames).detach().requires_grad_(True)
        terms = _render_terms(runner, local, _select(mel, indices, frames),
            _select(f0, indices, frames), _select(voiced, indices, frames),
            _select(mask, indices, frames), _select(reference, indices, frames * hop))
        part = terms.sum() / count
        local_gradient, = torch.autograd.grad(part, local, create_graph=False)
    return part.detach(), local_gradient.detach()


def _try_source_group(runner, parameters, mel, f0, voiced, mask, reference,
                      frames, members, count, *, offload=False):
    """CUDA OOM 返回空值供有界降级；其它异常原样交给正式失败诊断。

    捕获在独立栈帧内完成。返回后再 empty_cache，避免异常 traceback
    持有刚失败的整条声码器图。失败尝试不消耗 CPU/CUDA 随机流。
    """
    cuda = mel.device.type == 'cuda'
    cpu_rng = torch.get_rng_state() if cuda else None
    cuda_rng = torch.cuda.get_rng_state(mel.device) if cuda else None
    try:
        return _source_group(runner, parameters, mel, f0, voiced, mask, reference,
                             frames, members, count, offload=offload)
    except torch.OutOfMemoryError:
        if not cuda or offload:
            raise
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, mel.device)
        return None


def _record_memory_recovery(runner, *, frames, members, action):
    """降级留下独立日志，不计作新训练步，也不改曝光账本或配置指纹。"""
    stats = getattr(runner, 'waveform_recovery_stats', None)
    if stats is None:
        stats = runner.waveform_recovery_stats = {'split': 0, 'offload': 0}
    stats[action] += 1
    logger = getattr(runner, 'logger', None)
    if logger is not None:
        logger.write('波形工作集显存恢复', frames=frames, sentences=len(members),
                     action=action, whole_sentence=True, source_only=True)


class _SourceOnlyObjective(torch.autograd.Function):
    """缓存 dL/d声门参数，避免外层 backward 前保留所有整波形激活。

    外部损失权重、梯度累积和 GradScaler 的倍率由 backward 的上游导数
    统一相乘；这里不写任何叶子 .grad，也不更新模型或冻结声码器。
    """

    @staticmethod
    def forward(ctx, parameters, mel, f0, voiced, mask, reference, runner, groups):
        gradient = torch.zeros_like(parameters)
        total = parameters.new_zeros((), dtype=torch.float32)
        count = parameters.shape[0]
        pending = deque(groups)
        while pending:
            frames, members = pending.popleft()
            # 只收紧同长声码器工作集；Transformer 仍处理原完整主批次。
            budget = getattr(runner, '_waveform_cuda_capacity_frames', None)
            capacity = max(1, budget // frames) if budget is not None else len(members)
            if len(members) > capacity:
                pending.extendleft(reversed([(frames, members[start:start + capacity])
                    for start in range(0, len(members), capacity)]))
                continue
            offload_at = getattr(runner, '_waveform_cpu_save_min_frames', None)
            offload = offload_at is not None and frames * len(members) >= offload_at
            result = _try_source_group(runner, parameters, mel, f0, voiced, mask, reference,
                                       frames, members, count, offload=offload)
            if result is None:
                # 失败图在 helper 返回时已释放；不丢录音、不从半步状态重试主批次。
                torch.cuda.empty_cache()
                if len(members) > 1:
                    generator = getattr(runner.training_vocoder, 'generator', None)
                    if getattr(generator, 'noise_sigma', None) not in (None, 0, 0.):
                        # 随机声码器拆批会改变随机数分配，不能宣称等价。
                        raise RuntimeError('随机声码器不能使用确定性波形拆批恢复')
                    reduced = frames * max(1, len(members) // 2)
                    runner._waveform_cuda_capacity_frames = min(budget, reduced) if budget else reduced
                    action = 'split'
                else:
                    # 单句仍过大时将保存激活无损暂存到真实主机内存，计算仍在 GPU。
                    runner._waveform_cpu_save_min_frames = frames
                    action = 'offload'
                _record_memory_recovery(runner, frames=frames, members=members, action=action)
                pending.appendleft((frames, members))
                continue
            part, local_gradient = result
            indices = _member_selection(members, parameters.device)
            if isinstance(indices, slice):
                # 与取句范围完全相同，原位写入外层梯度缓冲；不建立复制图。
                gradient[indices, :frames].copy_(local_gradient)
            else:
                gradient[:, :frames].index_copy_(0, indices, local_gradient)
            total.add_(part)
            # 显式释放最后一个工作集的图，避免与下一次渲染的峰值重叠。
            del result, part, local_gradient
        ctx.save_for_backward(gradient)
        return total

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        gradient, = ctx.saved_tensors
        return gradient * upstream, None, None, None, None, None, None, None


def run_waveform_objective(runner, output, batch, step) -> torch.Tensor:
    """返回未乘 waveform 权重的逐句等权标量，供 add_waveform_loss 接入。

    旧配置缺少 waveform_gradient_mode 时使用 full；工作集默认 8 句/8192 帧。
    source_only 必须重新计算 source_filter(hidden.detach())，不能沿用已经
    连接 hidden 的 output['source_filter']。推理/验证禁用梯度时直接计算数值。
    """
    mode = getattr(runner.config.loss, 'waveform_gradient_mode', 'full')
    if mode not in ('full', 'source_only'):
        raise ValueError('waveform_gradient_mode 必须为 full 或 source_only')
    if runner.training_vocoder is None or step < runner.config.loss.waveform_start_step:
        return output['mel'].new_zeros(())
    lengths = batch['frame_lengths'].detach().cpu().tolist()
    mel = output['mel']
    if not lengths or len(lengths) != mel.shape[0] or max(lengths) > mel.shape[1]:
        raise ValueError('真实帧数与波形目标 batch 不匹配')
    hop = runner.config.audio['hop_size']
    if batch['waveform'].shape[1] < max(lengths) * hop:
        raise ValueError('录音目标短于真实帧数，不能静默截断')
    settings = runner.config.training
    # 默认仍是全部逐句目标。候选仅在训练中抽取完整录音，验证绝不抽样；
    # 独立counter随机流不会改变主干dropout、Reflow噪声或DataLoader批序。
    from training.waveform_sampling import make_plan
    plan = make_plan(runner, lengths, training=torch.is_grad_enabled() and runner.model.training)
    members = None if plan is None or plan['records'] == len(lengths) else torch.tensor(
        plan['members'], device=mel.device, dtype=torch.long)
    def selected(tensor):
        return tensor if members is None else tensor.index_select(0, members)
    if members is not None:
        lengths = [lengths[i] for i in plan['members']]
    groups = tuple(waveform_batches(lengths,
        getattr(settings, 'waveform_batch_size', 8),
        getattr(settings, 'waveform_batch_frames', 8192)))
    if mode == 'source_only':
        # 沿用调用者的混合精度上下文，兼容 bf16 hidden 与 float32 头权重；
        # 声码器及频谱运算随后单独禁用 autocast。
        hidden = selected(output['hidden'].detach())
        if not torch.is_autocast_enabled(hidden.device.type):
            # add_waveform_loss 也可能在已禁用 autocast 的上下文中调用本接口。
            # 此时显式匹配头权重精度，避免 bf16 hidden 触发 Linear dtype 错误。
            hidden = hidden.to(dtype=next(runner.model.source_filter.parameters()).dtype)
        parameters = runner.model.source_filter(hidden).float()
        parameters = parameters * selected(batch['frame_mask'])[..., None]
    with torch.autocast(device_type=mel.device.type, enabled=False):
        if mode == 'source_only':
            mel, f0 = selected(mel.detach()).float(), selected(output['f0'].detach()).float()
            # head 的参数保留梯度，hidden 和声学输出均停止反传。
        else:
            mel, f0 = mel.float(), output['f0'].float()
            parameters = output['source_filter'].float()
        voiced, mask = selected(output['voiced'].detach()), selected(batch['frame_mask'].detach())
        reference = selected(batch['waveform'].detach())
        if mode == 'source_only' and torch.is_grad_enabled() and parameters.requires_grad:
            # 仅将数值判定留在设备上收集；离开作用域先统一抛错，再返回外层
            # backward。未实现此受控接口的旧声码器仍保留原即时检查。
            deferred = getattr(runner.training_vocoder, 'defer_numeric_checks', None)
            checks = deferred(source_only=True) if callable(deferred) else nullcontext()
            with checks:
                result = _SourceOnlyObjective.apply(parameters, mel, f0, voiced, mask, reference, runner, groups)
            runner._pending_waveform_sampling = plan
            return result
        total = mel.new_zeros(())
        for frames, members in groups:
            indices = _member_selection(members, mel.device)
            total = total + _render_terms(runner, _select(parameters, indices, frames),
                _select(mel, indices, frames), _select(f0, indices, frames),
                _select(voiced, indices, frames), _select(mask, indices, frames),
                _select(reference, indices, frames * hop)).sum() / len(lengths)
        if plan is not None:
            runner._pending_waveform_sampling = plan
        return total
