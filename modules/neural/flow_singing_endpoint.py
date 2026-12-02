"""整句抽样的真实 Heun 终点纹理监督，只向 Flow 参数提供一阶梯度。

主 Mel/velocity 全批目标保持。这里显式定义为所抽完整乐句的纹理目标，
不声称单句的非线性清浊分组统计等于全批统计，也不执行波形反传。
默认由调用方跳过；旧配置不额外积分、不消耗 RNG、不产生监控零项。
"""
from __future__ import annotations

import math
from numbers import Real

import torch
from torch.utils.checkpoint import checkpoint

from modules.neural.flow_endpoint import _FlowScalarProxy, evaluation_mode


def flow_singing_endpoint_objective(
    flow, coarse, hidden, code, natural_logmel, acoustic_mask, voiced, seed, *,
    samples=1, steps=8, audio, mel_mean, mel_std, texture_weight=.15,
    structure_weight=0., structure_mel2ph=None, texture_frequency_hz=5000.,
    texture_window_frames=9, frame_mask=None,
    checkpointed=False, trim_padding=True,
):
    """返回唯一可导 endpoint_loss，以及已 detach 的真实终点和统计。

    采样只使用 CPU 局部生成器；噪声按原起点代理相同 seed/完整几何产生，
    再选择同一行，因此同一录音可直接核对起点。保留整句注意力上下文，
    frame_mask 与声学监督 mask 独立：无声学标签的帧仍可作为模型上下文。
    积分调用真实 flow.integrate，继承调用方的 AMP，不改主训练精度。
    默认不对临时 VJP 图重计算；显式 checkpointed=True 可恢复非重入重算，
    前后向均处于相同的 eval 范围。trim_padding默认省去所选完整乐句之后
    frame_mask全假的尾填充；先按原完整几何生成噪声，再裁计算并补回零，
    不使用声学监督掩码推断句长，未标注但有效的上下文仍参与全部积分。
    """
    for name, value in (('samples', samples), ('steps', steps)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} 必须是正整数；关闭时应由调用方完全跳过')
    if type(seed) is not int:
        raise ValueError('seed 必须是整数')
    if type(checkpointed) is not bool or type(trim_padding) is not bool:
        raise ValueError('checkpointed 与 trim_padding 必须为布尔执行开关')
    for name, value in (('texture_weight', texture_weight), ('structure_weight', structure_weight)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0.:
            raise ValueError(f'{name} 必须是有限非负数')
    if texture_weight + structure_weight <= 0.:
        raise ValueError('终点监督至少需要一个正权重')
    if (coarse.ndim != 3 or min(coarse.shape) < 1 or natural_logmel.shape != coarse.shape
            or hidden.ndim != 3 or hidden.shape[:2] != coarse.shape[:2]
            or code.ndim != 3 or code.shape[:2] != coarse.shape[:2]
            or acoustic_mask.shape != coarse.shape[:2] or voiced.shape != acoustic_mask.shape
            or acoustic_mask.dtype != torch.bool or voiced.dtype != torch.bool):
        raise ValueError('频谱、条件、声学监督和清浊的批次/时轴/类型不符')
    frame_mask = acoustic_mask if frame_mask is None else frame_mask
    if frame_mask.shape != acoustic_mask.shape or frame_mask.dtype != torch.bool:
        raise ValueError('frame_mask 必须为同形布尔张量')
    values = (coarse, hidden, code, natural_logmel)
    if (any(not value.is_floating_point() for value in values)
            or any(value.device != coarse.device for value in (*values, acoustic_mask, voiced, frame_mask))):
        raise ValueError('频谱/条件必须浮点，所有输入必须位于同一设备')
    if structure_weight > 0. and (not isinstance(structure_mel2ph, torch.Tensor)
            or structure_mel2ph.shape != acoustic_mask.shape or structure_mel2ph.device != coarse.device):
        raise ValueError('结构监督必须显式提供原始同形 mel2ph')
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        raise ValueError('真实终点的局部一阶 VJP 尚未验收 DDP')

    count = coarse.shape[0]
    selection = torch.randperm(count, device='cpu',
                               generator=torch.Generator(device='cpu').manual_seed(seed ^ 0x5EED))[:min(samples, count)]
    indices = selection.to(coarse.device)
    choose = lambda value: value.detach().index_select(0, indices)
    fixed_coarse, fixed_hidden, fixed_code = (choose(value) for value in (coarse, hidden, code))
    target, supervised = choose(natural_logmel), choose(acoustic_mask)
    observed_voiced, context_mask = choose(voiced), choose(frame_mask)
    generator = torch.Generator(device=coarse.device).manual_seed(seed)
    noise = torch.randn(coarse.shape, device=coarse.device, dtype=torch.float32,
                        generator=generator).index_select(0, indices).to(fixed_coarse)
    parameters = tuple(parameter for parameter in flow.parameters() if parameter.requires_grad)
    need_vjp = torch.is_grad_enabled() and bool(parameters)
    original_frames = fixed_coarse.shape[1]
    integration_frames = original_frames
    if trim_padding:
        # 保留到最后一个有效上下文帧，不能按有效帧数量截断：掩码中间
        # 可能有空洞。至少留一帧，使全空掩码也沿用原网络的零输出语义。
        positions = torch.arange(1, original_frames + 1, device=context_mask.device)
        last_context = torch.where(context_mask, positions[None, :], 0).amax()
        integration_frames = max(1, int(last_context.item()))

    with evaluation_mode(flow):
        def integrate(value):
            if integration_frames == original_frames:
                # 不需要裁尾时连视图构造顺序也保持；显式回退沿用原调用。
                return flow.integrate(value, fixed_hidden, fixed_code, context_mask, noise, steps)
            current = flow.integrate(value[:, :integration_frames], fixed_hidden[:, :integration_frames],
                fixed_code[:, :integration_frames], context_mask[:, :integration_frames],
                noise[:, :integration_frames], steps)
            if integration_frames < original_frames:
                # 原积分每一步都在frame_mask后归零；这里恢复相同对外几何，
                # 纹理窗口、清浊分组分母以及调用方审计仍读取完整原始时轴。
                current = torch.nn.functional.pad(current, (0, 0, 0, original_frames - integration_frames))
            return current

        # 默认直接保留本次局部图，完成VJP后立即释放；显式回退通过重算节约
        # 激活显存，重新计算仍使用相同AMP和eval模式，不自动改变执行策略。
        predicted = (checkpoint(integrate, fixed_coarse, use_reentrant=False, preserve_rng_state=False)
                     if need_vjp and checkpointed else integrate(fixed_coarse))
        parts = {}
        if texture_weight > 0.:
            from modules.neural.singing_texture import singing_texture_loss

            parts['singing_texture'] = singing_texture_loss(
                predicted, target, supervised, observed_voiced, audio=audio,
                mel_mean=mel_mean, mel_std=mel_std, frequency_hz=texture_frequency_hz,
                window_frames=texture_window_frames)
        if structure_weight > 0.:
            from modules.neural.singing_structure import singing_structure_loss

            parts['singing_structure'] = singing_structure_loss(
                predicted, target, supervised, observed_voiced, choose(structure_mel2ph),
                audio=audio, mel_mean=mel_mean, mel_std=mel_std)
        terms = [weight * parts[name]['loss'] for name, weight in
                 (('singing_texture', texture_weight), ('singing_structure', structure_weight)) if weight > 0.]
        combined = sum(terms)
        if need_vjp:
            gradients = torch.autograd.grad(combined, parameters, create_graph=False,
                                            retain_graph=False, allow_unused=True)
            if all(value is None for value in gradients):
                raise ValueError('真实终点与 Flow 参数未连接')
            loss = _FlowScalarProxy.apply(combined.detach(), gradients, *parameters)
        else:
            loss = combined.detach()
    return dict(endpoint_loss=loss, sample_indices=tuple(selection.tolist()),
                selected_records=len(selection), steps_actual=steps,
                endpoint_normalized_mel=predicted.detach(),
                **{name: {key: value.detach() for key, value in part.items()} for name, part in parts.items()})
