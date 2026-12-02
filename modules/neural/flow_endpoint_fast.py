"""独立终点省算候选：整句长度分桶、纯 padding 回收和一次性条件编码。

此文件不接管生产 runner。默认 fast 入口的积分公式、FP32、全部录音/有效帧/
频带、全批分母及一阶 Flow 梯度边界均与 flow_endpoint 相同。另有显式独立的
bf16 和 sampled 入口，它们分别属于精度变化和无偏估计策略，不能混称等梯度。
位置从原乐句零点开始，内部 mask 空洞保留，只回收最后一个有效帧之后的尾部。
批次和序列长度变化可能改变底层 GEMM/SDPA 的浮点归约，必须做容差对照，
不能把数学等价宣传为跨 GPU 逐位相同。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from numbers import Real

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from basics.masking import acoustic_supervision_mask
from modules.neural.blocks import apply_mask
from modules.neural.flow_endpoint import _FlowScalarProxy, evaluation_mode
from modules.neural.low_energy_objective import low_energy_mel_loss
from modules.neural.objective import masked_mean


@dataclass(frozen=True)
class EndpointBucket:
    """indices 是原录音行号，stop 是原时间轴上的右开终点，绝不重编号帧。"""

    indices: tuple[int, ...]
    stop: int


def endpoint_buckets(frame_mask, chunk_size=4, *, trim_padding=True, sort_by_length=True):
    """一次回传每行末端索引，避免每块 .item() 造成 GPU 同步。

    不用 mask.sum() 充当长度：中间可能有未知空洞；全无效行保留一帧零输出，
    以便注意力/卷积不接收空维。原监督分母及全局噪声仍使用原 B×T。
    """
    if (type(chunk_size) is not int or chunk_size < 1
            or frame_mask.ndim != 2 or frame_mask.dtype != torch.bool
            or min(frame_mask.shape) < 1):
        raise ValueError('需要非空二维布尔 frame_mask 和正整数录音块大小')
    if type(trim_padding) is not bool or type(sort_by_length) is not bool:
        raise ValueError('分桶选项必须为布尔值')
    count, frames = frame_mask.shape
    positions = torch.arange(1, frames + 1, device=frame_mask.device)
    lengths = (frame_mask.to(torch.int64) * positions).amax(-1).clamp_min(1).cpu().tolist()
    order = sorted(range(count), key=lambda index: (-lengths[index], index)) if sort_by_length else list(range(count))
    buckets = []
    for start in range(0, count, chunk_size):
        indices = tuple(order[start:start + chunk_size])
        stop = max(lengths[index] for index in indices) if trim_padding else frames
        buckets.append(EndpointBucket(indices, stop))
    return tuple(buckets)


def bucket_costs(frame_mask, buckets):
    """仅报告运算几何上界；平方项是注意力几何，不是实测耗时或提速倍数。"""
    count, frames = frame_mask.shape
    return {
        'records': count, 'original_frames': frames,
        'reference_padded_frame_cells': count * frames,
        'candidate_padded_frame_cells': sum(len(bucket.indices) * bucket.stop for bucket in buckets),
        'reference_attention_square_cells': count * frames * frames,
        'candidate_attention_square_cells': sum(len(bucket.indices) * bucket.stop ** 2 for bucket in buckets),
        'bucket_count': len(buckets),
        'buckets': [{'indices': list(bucket.indices), 'stop': bucket.stop} for bucket in buckets],
    }


def _integrate_prepared(model, coarse, hidden, code, mask, noise, steps, checkpointed,
                        velocity_precision='fp32'):
    """已 detach 的一次编码条件，沿原八步 Heun 求真正部署终点。

    调用方在整个分块前向和局部 VJP 内统一保持 eval，checkpoint 重算也处于
    同一模式；省去每个向量场求值反复遍历所有模块切换训练标志的 Python 开销。
    不拆分 velocity、不缓存 trainable 投影，避免改变共享图的梯度累积语义。
    """
    current = apply_mask(torch.lerp(noise, coarse, model.flow.t0), mask)
    delta = (1. - model.flow.t0) / steps

    def integrate_step(value, time):
        # 与原 helper 一样，仅积分前向/重算禁用 autocast；局部 VJP 在调用方
        # 原有的 autocast 上下文执行，不借省算之名改变梯度矩阵乘的执行精度。
        with torch.autocast(device_type=value.device.type, enabled=velocity_precision == 'bf16',
                            dtype=torch.bfloat16):
            first = model.flow.velocity(value, time, hidden, coarse, code, mask)
            # BF16 只作用于向量场算子，积分状态、Euler提案和Heun累计始终FP32。
            proposal = apply_mask(value.float() + delta * first.float(), mask)
            last = model.flow.velocity(proposal, time + delta, hidden, coarse, code, mask)
            return apply_mask(value.float() + .5 * delta * (first.float() + last.float()), mask)

    for index in range(steps):
        time = torch.full((coarse.shape[0],), model.flow.t0 + index * delta, device=coarse.device)
        current = (checkpoint(integrate_step, current, time, use_reentrant=False,
                              preserve_rng_state=False) if checkpointed and torch.is_grad_enabled()
                   else integrate_step(current, time))
    return current


def flow_endpoint_objective_fast(model, batch, *, seed, steps=None, checkpointed=True,
                                 chunk_size=4, full_weight=.1, low_weight=.2,
                                 logmel_threshold=-8., trim_padding=True, sort_by_length=True,
                                 velocity_precision='fp32'):
    """全量同目标候选；仅 endpoint_loss 带一阶 Flow 参数梯度。

    与原接口一样先在原 B×T×F 形状上产生局部随机噪声，再按原录音行号 gather。
    分母来自原批次，输出按原顺序 scatter 回原形状；纯 padding 明确恢复为零。
    coarse/hidden/state 用原 render_external 一次 eval/no_grad FP32 编码；
    不借用训练模式的 dropout 输出，不变更任何主目标或外部 condition 的梯度。
    """
    steps = model.config.model.flow_steps if steps is None else steps
    if velocity_precision not in ('fp32', 'bf16'):
        raise ValueError('向量场精度只接受显式 fp32 或 bf16 独立候选')
    if type(steps) is not int or steps < 1:
        raise ValueError('真实终点必须使用正整数积分步数')
    for name, weight in (('full_weight', full_weight), ('low_weight', low_weight)):
        if (isinstance(weight, bool) or not isinstance(weight, Real)
                or not math.isfinite(weight) or weight < 0.):
            raise ValueError(f'{name} 必须为有限非负常数')
    if (isinstance(logmel_threshold, bool) or not isinstance(logmel_threshold, Real)
            or not math.isfinite(logmel_threshold) or logmel_threshold >= 0.):
        raise ValueError('低能阈值必须是有限负自然对数 Mel 值')
    mask = batch['frame_mask']
    buckets = endpoint_buckets(mask, chunk_size, trim_padding=trim_padding, sort_by_length=sort_by_length)
    if batch['mel'].shape[:2] != mask.shape:
        raise ValueError('Mel 与原帧掩码几何不一致')
    device = batch['condition_f0'].device
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(batch['mel'].shape, dtype=torch.float32, device=device, generator=generator)
    parameters = tuple(parameter for parameter in model.flow.parameters() if parameter.requires_grad)
    need_vjp = torch.is_grad_enabled() and bool(parameters)
    accumulated = [None] * len(parameters)
    endpoint = torch.zeros_like(noise)

    # 本上下文覆盖所有 checkpoint 重算；异常退出也恢复每个模块的原训练标志。
    with evaluation_mode(model):
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            rendered = model.render_external(batch, batch['condition_f0'], batch['condition_voiced'],
                                             batch['condition_state'])
            coarse = rendered['normalized_mel'].detach().float()
            hidden = rendered['hidden'].detach().float()
            code = rendered['state'].detach().float()
            del rendered
            reference = batch['mel'].detach().float()
            target = (reference - model.config.model.mel_mean) / model.config.model.mel_std
            supervised = acoustic_supervision_mask(batch).detach()
            full_mask = supervised.to(target.dtype).unsqueeze(-1).expand_as(target)
            full_denominator = full_mask.sum().clamp_min(1)
            selected = (supervised.bool() & torch.isfinite(reference).all(dim=-1)
                        & (reference.mean(dim=-1) <= logmel_threshold))
            low_denominator = (selected.sum().to(target.dtype) * target.shape[-1]).clamp_min(1.)
            low_target = torch.where(selected.unsqueeze(-1), target, 0.)

        for bucket in buckets:
            indices = torch.tensor(bucket.indices, dtype=torch.int64, device=device)
            stop = bucket.stop

            def take(value):
                return value.index_select(0, indices)[:, :stop]

            current = _integrate_prepared(model, take(coarse), take(hidden), take(code),
                                           take(mask), take(noise), steps, checkpointed, velocity_precision)
            endpoint.index_copy_(0, indices, F.pad(current.detach(), (0, 0, 0, mask.shape[1] - stop)))
            if need_vjp:
                local_full = ((current.float() - take(target)).abs() * take(full_mask)).sum() / full_denominator
                local_low = (torch.where(take(selected).unsqueeze(-1), current.float(), 0.)
                             - take(low_target)).abs().sum() / low_denominator
                loss = full_weight * local_full + low_weight * local_low
                gradients = torch.autograd.grad(loss, parameters, create_graph=False,
                                                retain_graph=False, allow_unused=True)
                for index, gradient in enumerate(gradients):
                    if gradient is not None:
                        if accumulated[index] is None:
                            accumulated[index] = gradient
                        else:
                            accumulated[index].add_(gradient)
                del gradients, loss, local_low, local_full
            del current

    with torch.no_grad():
        full = masked_mean((endpoint.float() - target).abs(), supervised)
        low, frames = low_energy_mel_loss(endpoint, batch['mel'], supervised,
            mel_mean=model.config.model.mel_mean, mel_std=model.config.model.mel_std,
            logmel_threshold=logmel_threshold)
        value = full_weight * full + low_weight * low
    loss = _FlowScalarProxy.apply(value, tuple(accumulated), *parameters) if need_vjp else value
    return {'endpoint_loss': loss, 'endpoint_mel': full, 'endpoint_low_energy_mel': low,
            'endpoint_low_energy_frames': frames, 'endpoint_normalized_mel': endpoint,
            'endpoint_execution': {'variant': 'length_bucket_once_condition_v1' if velocity_precision == 'fp32'
                                   else 'length_bucket_once_condition_bf16_velocity_v1',
                                   'mathematically_same_objective': True,
                                   'strict_numeric_equivalence_claim': False,
                                   'fp32_reference_tolerance_parity_required': velocity_precision == 'fp32',
                                   'precision_change_requires_quality_gate': velocity_precision != 'fp32',
                                   'sampling': False, 'precision': velocity_precision,
                                   'heun_accumulator_precision': 'fp32',
                                   'condition_render_calls': 1,
                                   **bucket_costs(mask, buckets)}}


def flow_endpoint_objective_bf16(model, batch, **kwargs):
    """独立混合精度候选，不宣传与FP32逐位或严格同梯度，也未获质量采用。"""
    if 'velocity_precision' in kwargs:
        raise ValueError('此入口固定BF16向量场，不能以额外参数覆盖')
    return flow_endpoint_objective_fast(model, batch, velocity_precision='bf16', **kwargs)


@dataclass(frozen=True)
class EndpointSamplePlan:
    """独立抽样账本；只在主优化器成功提交后保存 generator_state_after。

    失败更新应恢复 before 状态，严禁在失败重试时悄悄换一组录音。该候选尚未
    接入正式 checkpoint；主线采用前需显式注册 policy/version 和两阶段提交。
    """

    population: int
    sample_count: int
    update_probability: float
    indices: tuple[int, ...]
    generator_state_before: torch.Tensor
    generator_state_after: torch.Tensor

    @property
    def inclusion_probability(self):
        return self.update_probability * self.sample_count / self.population

    def ledger(self):
        """日志只放状态摘要；可恢复的完整 ByteTensor 留在 checkpoint 字段。"""
        return {'version': 'endpoint.uniform_complete_record_ht.v1',
                'population': self.population, 'conditional_sample_count': self.sample_count,
                'update_probability': self.update_probability, 'selected_indices': list(self.indices),
                'per_record_inclusion_probability': self.inclusion_probability,
                'inverse_probability_weight': 1. / self.inclusion_probability,
                'selection_state_before_sha256': hashlib.sha256(self.generator_state_before.numpy().tobytes()).hexdigest(),
                'selection_state_after_sha256': hashlib.sha256(self.generator_state_after.numpy().tobytes()).hexdigest(),
                'estimator': 'sum(selected_record_global_normalized_losses / inclusion_probability)',
                'full_record_context': True, 'all_frequency_bins': True,
                'target_changed': False, 'gradient_estimator_strategy_changed': True,
                'conditional_record_total_variance': 'B^2*(1-m/B)*S_record^2/m',
                'unconditional_total_variance': 'Var(conditional_record_total)/q + (1/q-1)*full_total^2',
                'gradient_variance_measured': False}


def _validate_sample_plan(plan, population):
    if (not isinstance(plan, EndpointSamplePlan) or type(plan.population) is not int
            or plan.population != population or type(plan.sample_count) is not int
            or not 1 <= plan.sample_count <= population
            or isinstance(plan.update_probability, bool)
            or not isinstance(plan.update_probability, Real)
            or not math.isfinite(plan.update_probability) or not 0. < plan.update_probability <= 1.
            or len(plan.indices) not in (0, plan.sample_count)
            or (plan.update_probability == 1. and not plan.indices)
            or len(set(plan.indices)) != len(plan.indices)
            or any(type(index) is not int or not 0 <= index < population for index in plan.indices)):
        raise ValueError('完整录音 HT 抽样计划的总体、概率或索引无效')
    for state in (plan.generator_state_before, plan.generator_state_after):
        if state.device.type != 'cpu' or state.dtype != torch.uint8 or state.ndim != 1:
            raise ValueError('抽样器状态必须是可恢复的 CPU ByteTensor')
        # 在独立对象中验证状态，不能消耗调用进程或训练主随机流。
        torch.Generator(device='cpu').set_state(state)


def make_endpoint_sample_plan(population, sample_count, generator, *, update_probability=1.):
    """先抽本步是否计算，再从完整 B 行无放回均匀抽 m 行；π=q*m/B。

    这是明确的随机梯度估计策略变更，不是等梯度优化。q<1 的间歇必须乘
    1/q；q=1、m=B 才退化为全量。样本不能只从低能行挑选，否则全频监督有偏。
    """
    if (type(population) is not int or population < 1 or type(sample_count) is not int
            or not 1 <= sample_count <= population or generator.device.type != 'cpu'
            or isinstance(update_probability, bool) or not isinstance(update_probability, Real)
            or not math.isfinite(update_probability) or not 0. < update_probability <= 1.):
        raise ValueError('总体和抽样量为正整数，CPU局部generator，概率范围为(0,1]')
    before = generator.get_state().clone()
    enabled = bool(torch.rand((), generator=generator) < update_probability)
    indices = (tuple(torch.randperm(population, generator=generator)[:sample_count].tolist())
               if enabled else ())
    return EndpointSamplePlan(population, sample_count, float(update_probability), indices,
                              before, generator.get_state().clone())


def flow_endpoint_objective_sampled(model, batch, *, seed, sample_plan, steps=None,
                                    checkpointed=True, chunk_size=4, full_weight=.1,
                                    low_weight=.2, logmel_threshold=-8.):
    """无偏完整录音抽样候选；各指标明确命名为 estimate，不能冒充全量损失。

    HT 全频和低能分母都来自原 B×T×F，且保持全频/低能原权重。选中录音保留
    原 token 上下文、有效时间和全部频带；只裁去选中组最后有效帧之后的零尾。
    主 Mel/Reflow 的48条整句曝光由调用方保持，此 helper 只估计新增辅助项。
    本候选仍需同父等曝光音质 A/B、CUDA AMP/速度和正式抽样账本恢复验收。
    """
    steps = model.config.model.flow_steps if steps is None else steps
    if type(steps) is not int or steps < 1 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('Heun步数和录音块大小必须是正整数')
    for value in (full_weight, low_weight):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0.:
            raise ValueError('目标权重必须为有限非负常数')
    if (isinstance(logmel_threshold, bool) or not isinstance(logmel_threshold, Real)
            or not math.isfinite(logmel_threshold) or logmel_threshold >= 0.):
        raise ValueError('低能阈值必须是有限负自然对数 Mel 值')
    mask = batch['frame_mask']
    if mask.ndim != 2 or mask.dtype != torch.bool or min(mask.shape) < 1:
        raise ValueError('需要非空原二维布尔帧掩码')
    _validate_sample_plan(sample_plan, mask.shape[0])
    if batch['mel'].shape[:2] != mask.shape:
        raise ValueError('Mel与原帧掩码几何不一致')
    parameters = tuple(parameter for parameter in model.flow.parameters() if parameter.requires_grad)
    need_vjp = torch.is_grad_enabled() and bool(parameters)
    accumulated = [None] * len(parameters)
    device = batch['condition_f0'].device
    with torch.no_grad():
        reference = batch['mel'].detach().float()
        target = (reference - model.config.model.mel_mean) / model.config.model.mel_std
        supervised = acoustic_supervision_mask(batch).detach()
        full_denominator = (supervised.sum().to(target.dtype) * target.shape[-1]).clamp_min(1.)
        low_mask = (supervised & torch.isfinite(reference).all(dim=-1)
                    & (reference.mean(-1) <= logmel_threshold))
        low_denominator = (low_mask.sum().to(target.dtype) * target.shape[-1]).clamp_min(1.)
    full_estimate = reference.new_zeros(())
    low_estimate = reference.new_zeros(())
    record_values = []
    selected_endpoint = []
    row_order = []
    ledger = sample_plan.ledger()
    ledger['executed'] = bool(sample_plan.indices)

    if sample_plan.indices:
        # 先从原形状取同一局部噪声，再按原行号选择，绝不因抽样更换终点目标。
        noise = torch.randn(batch['mel'].shape, dtype=torch.float32, device=device,
                            generator=torch.Generator(device=device).manual_seed(seed))
        selected_rows = torch.tensor(sample_plan.indices, device=device, dtype=torch.int64)
        selected_mask = mask.index_select(0, selected_rows)
        buckets = endpoint_buckets(selected_mask, chunk_size)
        selected_stop = max(bucket.stop for bucket in buckets)
        # token轴与帧轴可能同长，必须用显式帧键，不得按第二维尺寸猜测。
        frame_keys = {'frame_mask', 'mel2ph', 'note_midi', 'note_rest', 'note_phase', 'phone_phase',
                      'note_duration', 'mel', 'f0', 'voiced', 'condition_f0', 'condition_voiced',
                      'condition_state', 'condition_features'}
        subset = {}
        # 正式批次同时含 CUDA 声学张量及留在 CPU 的 frame_lengths 等元信息。
        # 每个张量只能使用其自身设备上的行号；按设备复用索引，避免逐字段拷贝。
        # 不将这些 CPU 元信息整体搬到 GPU，也不改变原批次或主目标的输入。
        row_indices_by_device = {selected_rows.device: selected_rows}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == mask.shape[0]:
                if value.device not in row_indices_by_device:
                    row_indices_by_device[value.device] = selected_rows.to(device=value.device)
                value = value.index_select(0, row_indices_by_device[value.device])
                if key in frame_keys:
                    value = value[:, :selected_stop]
            subset[key] = value
        with evaluation_mode(model):
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                rendered = model.render_external(subset, subset['condition_f0'], subset['condition_voiced'],
                                                 subset['condition_state'])
                coarse, hidden, code = (rendered[key].detach().float()
                                       for key in ('normalized_mel', 'hidden', 'state'))
                del rendered
            for bucket in buckets:
                ids = torch.tensor(bucket.indices, device=device, dtype=torch.int64)
                original_ids = selected_rows.index_select(0, ids)
                stop = bucket.stop
                current = _integrate_prepared(model, coarse.index_select(0, ids)[:, :stop],
                    hidden.index_select(0, ids)[:, :stop], code.index_select(0, ids)[:, :stop],
                    selected_mask.index_select(0, ids)[:, :stop], noise.index_select(0, original_ids)[:, :stop],
                    steps, checkpointed)
                target_rows = target.index_select(0, original_ids)[:, :stop]
                full_rows = supervised.index_select(0, original_ids)[:, :stop]
                low_rows = low_mask.index_select(0, original_ids)[:, :stop]
                full_by_record = ((current.float()-target_rows).abs() * full_rows.unsqueeze(-1)).sum((1, 2)) / full_denominator
                low_by_record = (torch.where(low_rows.unsqueeze(-1), current.float(), 0.)
                    - torch.where(low_rows.unsqueeze(-1), target_rows, 0.)).abs().sum((1, 2)) / low_denominator
                scalar = (full_weight * full_by_record + low_weight * low_by_record).sum() / sample_plan.inclusion_probability
                if need_vjp:
                    gradients = torch.autograd.grad(scalar, parameters, allow_unused=True)
                    for index, gradient in enumerate(gradients):
                        if gradient is not None:
                            if accumulated[index] is None:
                                accumulated[index] = gradient
                            else:
                                accumulated[index].add_(gradient)
                    del gradients
                full_estimate += full_by_record.detach().sum() / sample_plan.inclusion_probability
                low_estimate += low_by_record.detach().sum() / sample_plan.inclusion_probability
                record_values.extend((full_weight * full_by_record.detach()
                                      + low_weight * low_by_record.detach()).cpu().tolist())
                row_order.extend(original_ids.cpu().tolist())
                selected_endpoint.append(F.pad(current.detach(), (0, 0, 0, mask.shape[1]-stop)))
                del current, scalar, full_by_record, low_by_record
        ledger['conditional_condition_render_calls'] = 1
        ledger['conditional_geometry'] = bucket_costs(selected_mask, buckets)
    ledger['global_full_denominator'] = float(full_denominator)
    ledger['global_low_denominator'] = float(low_denominator)
    ledger['sampled_record_weighted_global_contributions'] = record_values
    # m=1 不能估计记录方差，必须保留不可估状态，不能伪报为0。
    ledger['conditional_record_total_variance_estimate'] = None
    if len(record_values) > 1:
        values = torch.tensor(record_values, dtype=torch.float64)
        ledger['conditional_record_total_variance_estimate'] = float(
            sample_plan.population ** 2 * (1.-sample_plan.sample_count/sample_plan.population)
            / sample_plan.sample_count * values.var(unbiased=True))
    ledger['variance_estimate_scope'] = 'conditional_uniform_record_total_only_not_gradient_or_unconditional_variance'
    value = full_weight * full_estimate + low_weight * low_estimate
    loss = _FlowScalarProxy.apply(value, tuple(accumulated), *parameters) if need_vjp else value
    endpoint = (torch.cat(selected_endpoint) if selected_endpoint
                else reference.new_zeros((0, mask.shape[1], reference.shape[2])))
    return {'endpoint_loss_estimate': loss, 'endpoint_mel_estimate': full_estimate,
            'endpoint_low_energy_mel_estimate': low_estimate,
            'population_low_energy_frames': low_mask.sum().detach(),
            'sampled_endpoint_normalized_mel': endpoint,
            'sampled_original_indices': tuple(row_order), 'endpoint_sampling_ledger': ledger,
            'sampler_state_after': sample_plan.generator_state_after.clone()}
