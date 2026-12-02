"""实际部署 Heun 终点的全频补充监督：仅向 Flow 参数提供一阶梯度。

每块保留完整乐句/频带，分母来自全批次。原 Mel、velocity 与声门波形目标
均不被替换。coarse/hidden/state 独立 eval 求值后 detach，随机数只来自局部
Generator；中性默认由调用方直接跳过。逐块 VJP 不写入 .grad，最终代理标量
接受正常 backward 的累积、warmup 和 AMP GradScaler 上游缩放。

本实现仅保证单进程一阶梯度；生产 runner 对开启该项的 DDP 显式拒绝。
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from numbers import Real

import torch
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import checkpoint

from basics.masking import acoustic_supervision_mask
from modules.neural.blocks import apply_mask
from modules.neural.low_energy_objective import low_energy_mel_loss
from modules.neural.objective import masked_mean


@contextmanager
def evaluation_mode(module):
    """仅改变本次计算的dropout模式，退出逐模块恢复，不改变requires_grad。"""
    states = [(item, item.training) for item in module.modules()]
    try:
        module.eval()
        yield
    finally:
        for item, training in states:
            item.training = training


def _endpoint_chunk(model, batch, noise, steps, checkpointed):
    """只在录音维分块；每条录音仍保留完整时轴和所有注意力上下文。"""
    device = noise.device
    with evaluation_mode(model), torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        rendered = model.render_external(batch, batch['condition_f0'], batch['condition_voiced'],
                                         batch['condition_state'])
    coarse = rendered['normalized_mel'].detach().float()
    # 新身份分支与生产积分共用 flow_hidden；旧版本缺少该键时沿用原 hidden。
    # 保留既有 detach 合同：该辅助项只训练 Flow，不向身份投影或共享主干回传。
    hidden = rendered.get('flow_hidden', rendered['hidden']).detach().float()
    code = rendered['state'].detach().float()
    mask = batch['frame_mask']
    current = apply_mask(torch.lerp(noise, coarse, model.flow.t0), mask)
    delta = (1. - model.flow.t0) / steps

    def integrate_step(current, time):
        # 两层重计算的反向也必须关闭dropout，保证同一个部署向量场。
        with evaluation_mode(model.flow), torch.autocast(device_type=device.type, enabled=False):
            first = model.flow.velocity(current, time, hidden, coarse, code, mask)
            proposal = apply_mask(current + delta * first, mask)
            last = model.flow.velocity(proposal, time + delta, hidden, coarse, code, mask)
            return apply_mask(current + .5 * delta * (first + last), mask)

    for index in range(steps):
        time = torch.full((coarse.shape[0],), model.flow.t0 + index * delta, device=device)
        current = (checkpoint(integrate_step, current, time, use_reentrant=False,
                              preserve_rng_state=False) if checkpointed and torch.is_grad_enabled()
                   else integrate_step(current, time))
    return current



class _FlowScalarProxy(torch.autograd.Function):
    """前向保持真实标量值，反向把已累加的 VJP 交给真实 Flow 参数。

    局部 autograd.grad 不写 parameter.grad。最终主 backward 的上游系数
    （例如 warmup 或总损失缩放）仍乘进 VJP，参数叶节点由正常引擎累积。
    因此保存的一阶梯度不会因释放积分图而丢掉 Flow 更新。
    """

    @staticmethod
    def forward(ctx, value, gradients, *parameters):
        active = tuple((index, gradient) for index, gradient in enumerate(gradients)
                       if gradient is not None)
        ctx.parameter_count = len(parameters)
        ctx.active_indices = tuple(index for index, _ in active)
        # 同时保存参数版本，避免调用者在求 VJP 与最终 backward 之间修改参数。
        # 参数只被引用；额外持有的梯度空间约为一份可训练 Flow 参数大小。
        ctx.save_for_backward(*parameters, *(gradient for _, gradient in active))
        return value.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        saved = ctx.saved_tensors
        result = [None] * ctx.parameter_count
        for index, gradient in zip(ctx.active_indices, saved[ctx.parameter_count:], strict=True):
            result[index] = upstream * gradient
        return (None, None, *result)


def flow_endpoint_objective(model, batch, *, seed, steps=None, checkpointed=True,
                           chunk_size=4, full_weight=.1, low_weight=.2, logmel_threshold=-8.):
    """生产终点辅助：逐录音块计算一阶 VJP，再由正常 backward 统一累加。

    endpoint_loss 是唯一带梯度的加权辅助标量。原接口的两个未加权损失和
    endpoint_normalized_mel 仅供记录数值，不能再拿它们构造可反传目标。
    使用方式：total = original_total + warmup_scale * result['endpoint_loss']。
    full_weight/low_weight 在调用前确定；外部共同系数仍可任意缩放。

    完整噪声先用局部 generator 产生，录音块不切时轴和频带。coarse、
    hidden、state 的 detach 与部署八步 Heun 全部复用原 _endpoint_chunk。
    本接口只支持一阶参数梯度；不提供终点输出 VJP、二阶导数或 DDP 保证。
    """
    steps = model.config.model.flow_steps if steps is None else steps
    if type(steps) is not int or steps < 1:
        raise ValueError('真实终点必须使用正整数积分步数')
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('录音分块大小必须为正整数')
    for name, weight in (('full_weight', full_weight), ('low_weight', low_weight)):
        if (isinstance(weight, bool) or not isinstance(weight, Real)
                or not math.isfinite(weight) or weight < 0.):
            raise ValueError(f'{name} 必须为有限非负常数；共同动态系数应在 endpoint_loss 外应用')
    if (isinstance(logmel_threshold, bool) or not isinstance(logmel_threshold, Real)
            or not math.isfinite(logmel_threshold) or logmel_threshold >= 0.):
        raise ValueError('低能阈值必须是有限负自然对数 Mel 值')
    device = batch['condition_f0'].device
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(batch['mel'].shape, dtype=torch.float32, device=device, generator=generator)
    count = noise.shape[0]
    if count < 1:
        raise ValueError('录音批次不能为空')
    parameters = tuple(parameter for parameter in model.flow.parameters() if parameter.requires_grad)
    need_vjp = torch.is_grad_enabled() and bool(parameters)
    accumulated = [None] * len(parameters)
    endpoints = []

    # 分母与分组来自全 B、全时间和全部 Mel 单元，绝不是各块均值的平均。
    # 低能组严格复制原 helper 的 GT 有限性、阈值和声学 mask 语义。
    with torch.no_grad():
        reference = batch['mel'].detach().float()
        target = (reference - model.config.model.mel_mean) / model.config.model.mel_std
        supervised = acoustic_supervision_mask(batch).detach()
        full_mask = supervised.to(target.dtype).unsqueeze(-1).expand_as(target)
        full_denominator = full_mask.sum().clamp_min(1)
        selected = (supervised.bool() & torch.isfinite(reference).all(dim=-1)
                    & (reference.mean(dim=-1) <= logmel_threshold))
        low_denominator = (selected.sum().to(target.dtype) * target.shape[-1]).clamp_min(1.)
        low_target = torch.where(selected.unsqueeze(-1), target, 0.)

    for start in range(0, count, chunk_size):
        stop = min(count, start + chunk_size)
        subset = {key: (value[start:stop] if isinstance(value, torch.Tensor)
                       and value.ndim > 0 and value.shape[0] == count else value)
                  for key, value in batch.items()}
        current = _endpoint_chunk(model, subset, noise[start:stop], steps, checkpointed)
        # 仅保存完整终点的数值。用于 Flow 反传的是下方累计 VJP 和代理标量。
        endpoints.append(current.detach())
        if need_vjp:
            local_full = ((current.float() - target[start:stop]).abs()
                          * full_mask[start:stop]).sum() / full_denominator
            chosen_prediction = torch.where(selected[start:stop].unsqueeze(-1), current.float(), 0.)
            local_low = (chosen_prediction - low_target[start:stop]).abs().sum() / low_denominator
            local_loss = full_weight * local_full + low_weight * local_low
            # 这张图只含本块 Flow 积分，不含先前已建立的主 Mel/Flow 目标图。
            # 不调用 backward、不写 .grad、不 retain 图，也不对最终参数梯度 detach。
            gradients = torch.autograd.grad(local_loss, parameters, create_graph=False,
                                            retain_graph=False, allow_unused=True)
            for index, gradient in enumerate(gradients):
                if gradient is not None:
                    if accumulated[index] is None:
                        accumulated[index] = gradient
                    else:
                        accumulated[index].add_(gradient)
            # 防止循环变量继续持有本块积分图，下一块只携带 O(Flow 参数) 的 VJP。
            del local_full, local_low, local_loss, chosen_prediction, gradients
        del current, subset

    # 监控值再次使用原公式、全批归约顺序；不会把块标量求和的舍入差异
    # 冒充目标变化。此处没有积分计算图，也不触碰原主目标的激活。
    with torch.no_grad():
        current = torch.cat(endpoints, dim=0)
        full = masked_mean((current.float() - target).abs(), supervised)
        low, frames = low_energy_mel_loss(
            current, batch['mel'], supervised, mel_mean=model.config.model.mel_mean,
            mel_std=model.config.model.mel_std, logmel_threshold=logmel_threshold)
        value = full_weight * full + low_weight * low
    loss = _FlowScalarProxy.apply(value, tuple(accumulated), *parameters) if need_vjp else value
    return {'endpoint_loss': loss, 'endpoint_mel': full, 'endpoint_low_energy_mel': low,
            'endpoint_low_energy_frames': frames, 'endpoint_normalized_mel': current}

