"""部署起点的一阶Euler预测代理；不是八步Heun实际部署终点。

复用训练forward的coarse/hidden/code并全部detach，不重跑ACO编码。
只将Flow暂切eval并执行一次t0速度，局部Generator不消耗主训练RNG。
GT只用于低能组选择及对称重建，不能进入起点、条件或速度输入。
"""
from __future__ import annotations

import math
from numbers import Real

import torch

from modules.neural.blocks import apply_mask
from modules.neural.flow_endpoint import _FlowScalarProxy, evaluation_mode
from modules.neural.low_energy_objective import low_energy_mel_loss


def flow_start_terminal_objective(flow, coarse, hidden, code, natural_logmel, acoustic_mask,
                                  seed, logmel_threshold=-8., *, mel_mean=-5., mel_std=2.,
                                  texture_ratio=0., texture_voiced=None, texture_audio=None,
                                  texture_frequency_hz=5000., texture_window_frames=9,
                                  structure_ratio=0., structure_voiced=None, structure_mel2ph=None,
                                  structure_audio=None):
    """返回与velocity helper同名的唯一可反传标量和detached低能统计。

    coarse/velocity/Euler预测属于标准化Mel空间；GT与筛选阈值属于自然
    对数Mel。Flow本身无配置，调用方必须显式传实际model.mel_mean/std；
    签名默认值只为约定接口，不能据此推断检查点的真实归一化配置。
    起点为(1-t0)*noise+t0*coarse.detach，先按原部署规则屏蔽padding。
    预测为start+(1-t0)*v(start,t0)。完整低能组/全频归一，不抽样、不硬静音。

    hidden来自训练forward，可能已经带有训练dropout；只有Flow改为eval。
    因此这是复用训练条件的部署起点代理，不是完整ACO eval部署或Heun终点。
    新增图只含Flow参数，局部VJP不写.grad、无需保留新图；统一backward仍
    正常施加外部权重/GradScaler。仅支持单进程一阶梯度，未作质量采用。
    """
    for name, value in (('logmel_threshold', logmel_threshold), ('mel_mean', mel_mean),
                        ('mel_std', mel_std), ('t0', flow.t0)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f'{name}必须是有限实数')
    if logmel_threshold >= 0. or mel_std <= 0. or not 0. <= flow.t0 < 1.:
        raise ValueError('低能阈值必须负数、Mel标准差必须正数、t0必须属于[0,1)')
    if type(seed) is not int:
        raise ValueError('seed必须是整数，不能使用布尔值')
    if (coarse.ndim != 3 or coarse.shape != natural_logmel.shape or min(coarse.shape) < 1
            or hidden.ndim != 3 or hidden.shape[:2] != coarse.shape[:2] or hidden.shape[-1] < 1
            or code.ndim != 3 or code.shape[:2] != coarse.shape[:2] or code.shape[-1] < 1
            or acoustic_mask.shape != coarse.shape[:2] or acoustic_mask.dtype != torch.bool):
        raise ValueError('coarse/GT必须同形[批次,帧,Mel]，条件与布尔声学掩码必须同批同帧')
    tensors = (coarse, hidden, code, natural_logmel)
    if any(not value.is_floating_point() for value in tensors):
        raise ValueError('频谱和条件必须为浮点张量')
    if any(value.device != coarse.device for value in (*tensors, acoustic_mask)):
        raise ValueError('频谱、条件和声学掩码必须位于同一设备')
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        raise ValueError('起点代理的一阶VJP尚未验收DDP')
    if (isinstance(texture_ratio, bool) or not isinstance(texture_ratio, Real)
            or not math.isfinite(texture_ratio) or texture_ratio < 0.):
        raise ValueError('演唱纹理相对权重必须是有限非负数')
    if texture_ratio > 0. and (not isinstance(texture_voiced, torch.Tensor)
                              or not isinstance(texture_audio, dict)):
        raise ValueError('开启演唱纹理必须显式传入原观测清浊与音频规格')
    if (isinstance(structure_ratio, bool) or not isinstance(structure_ratio, Real)
            or not math.isfinite(structure_ratio) or structure_ratio < 0.):
        raise ValueError('演唱结构相对权重必须为有限非负数')
    if structure_ratio > 0. and (not isinstance(structure_voiced, torch.Tensor)
                                or not isinstance(structure_mel2ph, torch.Tensor)
                                or not isinstance(structure_audio, dict)):
        raise ValueError('演唱结构必须显式传入观测清浊、原mel2ph与音频规格')

    fixed_coarse, fixed_hidden, fixed_code = coarse.detach(), hidden.detach(), code.detach()
    mask = acoustic_mask.detach()
    generator = torch.Generator(device=coarse.device).manual_seed(seed)
    noise = torch.randn(coarse.shape, device=coarse.device, dtype=torch.float32, generator=generator)
    start = apply_mask((1.-flow.t0)*noise+flow.t0*fixed_coarse.float(), mask)
    time = torch.full((coarse.shape[0],), flow.t0, device=coarse.device, dtype=torch.float32)
    parameters = tuple(parameter for parameter in flow.parameters() if parameter.requires_grad)

    # eval覆盖本次前向与局部反向；逐模块保存/恢复，异常时也不改变主训练状态。
    # 不另开autocast，不宣称与其它精度策略逐位等价；沿用调用方精度上下文。
    with evaluation_mode(flow):
        velocity = flow.velocity(start.to(fixed_hidden.dtype), time, fixed_hidden,
                                 fixed_coarse, fixed_code, mask)
        predicted = apply_mask(start+(1.-flow.t0)*velocity.float(), mask)
        raw_loss, frames = low_energy_mel_loss(
            predicted, natural_logmel.detach(), mask, mel_mean=mel_mean, mel_std=mel_std,
            logmel_threshold=logmel_threshold)
        texture = None
        structure = None
        combined = raw_loss
        if texture_ratio > 0.:
            from modules.neural.singing_texture import singing_texture_loss

            texture = singing_texture_loss(
                predicted, natural_logmel, mask, texture_voiced, audio=texture_audio,
                mel_mean=mel_mean, mel_std=mel_std, frequency_hz=texture_frequency_hz,
                window_frames=texture_window_frames)
            # 复用这一次起点预测，只做一次组合VJP。外部仍乘原低能权重，
            # texture_ratio由两项实际warmup权重之比给出，防止漏乘/重乘。
            combined = raw_loss + texture_ratio * texture['loss']
        if structure_ratio > 0.:
            from modules.neural.singing_structure import singing_structure_loss

            structure = singing_structure_loss(
                predicted, natural_logmel, mask, structure_voiced, structure_mel2ph,
                audio=structure_audio, mel_mean=mel_mean, mel_std=mel_std)
            # 继续复用同一个t0速度图；与旧项合并后只求一次Flow局部VJP。
            # 统计目标只取GT，原GT不会进入速度条件或部署起点。
            combined = combined + structure_ratio * structure['loss']
        if torch.is_grad_enabled() and parameters:
            if not combined.requires_grad:
                raise ValueError('起点速度已断开Flow参数，不能伪装成可反传目标')
            gradients = torch.autograd.grad(combined, parameters, create_graph=False,
                                            retain_graph=False, allow_unused=True)
            if all(gradient is None for gradient in gradients):
                raise ValueError('起点速度未连接当前Flow参数')
            loss = _FlowScalarProxy.apply(combined.detach(), gradients, *parameters)
        else:
            loss = combined.detach()
    result = {'terminal_proxy_loss': loss,
            'terminal_proxy_low_energy_l1': raw_loss.detach(),
            'terminal_proxy_low_energy_frames': frames.detach(),
            'terminal_proxy_low_energy_bins': (frames*coarse.shape[-1]).detach()}
    if texture is not None:
        result['singing_texture'] = {name: value.detach() for name, value in texture.items()}
    if structure is not None:
        result['singing_structure'] = {name: value.detach() for name, value in structure.items()}
    return result
