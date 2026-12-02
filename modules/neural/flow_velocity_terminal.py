"""复用原一次训练velocity的线性路径终点代理；不是部署八步Heun终点。

对训练直线路径，remaining_time*(predicted_velocity-expected_velocity)
是该点以预测速度直达t=1时相对于真实GT的误差。目标速度必须来自原训练
算术，不能从有舍入的path反解，更不能把低能真实GT改成零Mel。

本helper不运行模型、不抽随机数、不积分、不抽录音或频带。它对原全部低能
GT帧计算对称L1，先求仅Flow参数的一阶VJP，再经原_FlowScalarProxy交给
最终统一backward。因此原Mel/原Flow/声门source_only梯度边界均由调用方保持。
它额外执行一次Flow局部反向，不承诺零开销、速度达标或气噪质量已修复。
"""
from __future__ import annotations

import math
from numbers import Real

import torch

from modules.neural.flow_endpoint import _FlowScalarProxy


def flow_velocity_terminal_objective(flow, components, natural_logmel, acoustic_mask,
                                     *, logmel_threshold=-8.):
    """返回唯一带梯度的terminal_proxy_loss及明确命名的detached监控项。

    调用方式：parts=flow.training_loss(...,return_components=True)，原Flow目标
    仍用parts['loss']；最终total=original_total+weight*result['terminal_proxy_loss']。
    weight/warmup/AMP GradScaler仍由正常最终backward统一施加，局部VJP不写.grad。
    retain_graph=True是必要条件：同一velocity图稍后还要接受原Flow监督反向。
    只支持单进程一阶梯度；DDP/二阶导/真实训练质量由主线另行验收。
    """
    if (isinstance(logmel_threshold, bool) or not isinstance(logmel_threshold, Real)
            or not math.isfinite(logmel_threshold) or logmel_threshold >= 0.):
        raise ValueError('低能阈值必须为有限负自然对数Mel值')
    if not isinstance(components, dict) or any(key not in components for key in
            ('loss', 'predicted_velocity', 'expected_velocity', 'time')):
        raise ValueError('必须复用training_loss(return_components=True)的真实原计算分量')
    predicted, expected, time = (components[key] for key in ('predicted_velocity', 'expected_velocity', 'time'))
    if (natural_logmel.ndim != 3 or predicted.shape != natural_logmel.shape
            or expected.shape != predicted.shape or acoustic_mask.shape != predicted.shape[:2]
            or acoustic_mask.dtype != torch.bool or time.shape != (predicted.shape[0],)
            or min(predicted.shape) < 1):
        raise ValueError('速度、GT、时间及声学布尔掩码几何不一致')
    if any(value.device != predicted.device for value in (expected, time, natural_logmel, acoustic_mask)):
        raise ValueError('已计算的速度/GT/时间/掩码必须位于同一设备')
    with torch.no_grad():
        reference = natural_logmel.detach().float()
        selected = (acoustic_mask.detach() & torch.isfinite(reference).all(-1)
                    & (reference.mean(-1) <= logmel_threshold))
        frames = selected.sum()
        denominator = (frames.to(torch.float32) * predicted.shape[-1]).clamp_min(1.)
        remaining = (1. - time.detach().float())[:, None, None]
    # 在做差前屏蔽非入选单元，防止无监督padding里的NaN/Inf乘零污染目标。
    # expected_velocity仍是原GT/noise直接算出的目标；这里只切断目标本身的梯度。
    chosen = selected.unsqueeze(-1)
    prediction = torch.where(chosen, predicted.float(), 0.)
    target_velocity = torch.where(chosen, expected.detach().float(), 0.)
    residual = remaining * (prediction-target_velocity)
    local_loss = residual.abs().sum() / denominator
    parameters = tuple(parameter for parameter in flow.parameters() if parameter.requires_grad)
    if torch.is_grad_enabled() and parameters:
        if not predicted.requires_grad:
            raise ValueError('训练分量已被detach，不能伪装成可反传的终点代理')
        gradients = torch.autograd.grad(local_loss, parameters, retain_graph=True,
                                        create_graph=False, allow_unused=True)
        if all(gradient is None for gradient in gradients):
            raise ValueError('提供的速度图未连接当前Flow参数')
        loss = _FlowScalarProxy.apply(local_loss.detach(), gradients, *parameters)
    else:
        loss = local_loss.detach()
    return {'terminal_proxy_loss': loss,
            'terminal_proxy_low_energy_l1': local_loss.detach(),
            'terminal_proxy_low_energy_frames': frames.detach(),
            'terminal_proxy_low_energy_bins': (frames * predicted.shape[-1]).detach()}
