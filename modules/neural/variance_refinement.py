"""VAR 代理防塌缩目标的显式版本候选，不增加模型参数或推理输出。

旧目标使用预测自身的方差：常量预测处梯度为零；与参考反向的变化也能
满足方差下界。版本 1 只奖励与原分析器代理同向的协方差，使完全塌缩时
仍有恢复方向。它只作用于九维代理预测，不给具名声乐状态分配真值。
调用方沿用原 acoustic_proxy、warmup 和 proxy_anti_collapse 系数。
"""
from __future__ import annotations

import math
from numbers import Real

import torch


def proxy_spread_loss(predicted: torch.Tensor, reference: torch.Tensor,
                      quality: torch.Tensor, *, revision: int = 0,
                      variance_fraction: float = .25,
                      minimum_reference_variance: float = .01) -> torch.Tensor:
    """返回可反传标量；默认版本 0 保留 SplitObjective 的旧公式。

    输入均为同形 [B,T,C] 浮点张量；quality 必须是预处理给出的有限非负
    置信权重，调用方已合并有效掩码。参考及质量在版本 1 中明确 detach，
    仅预测支路获得梯度；质量为零的位置不参与值或梯度。有效位置若含
    NaN/Inf，损失继续暴露该错误，不将其悄悄排除来改善统计。

    令 a=variance_fraction、v=Var(reference)、c=Cov(predicted,reference)。
    旧项为 relu(a*v-Var(predicted))；新项为 relu(a*v-sqrt(a)*c)。
    对权重和至少为 1 的通道，predicted=s*reference+b 时新项要求
    s>=sqrt(a)，保留原项对正向
    缩放的最小幅度门槛。常量预测的初始损失相同，但新项有沿参考的梯度。
    统计仍沿用旧 B、T 合并和分母下限 1，避免同时改变批次/质量权重语义。
    """
    if type(revision) is not int or revision not in (0, 1):
        raise ValueError('VAR 代理展开目标版本只能为 0 或 1')
    if (predicted.ndim != 3 or predicted.shape != reference.shape
            or predicted.shape != quality.shape or min(predicted.shape) < 1):
        raise ValueError('VAR 代理预测、参考、质量必须为同形非空 [B,T,C]')
    if (any(not value.is_floating_point() for value in (predicted, reference, quality))
            or any(value.device != predicted.device for value in (reference, quality))):
        raise ValueError('VAR 代理预测、参考、质量必须为同设备浮点张量')
    for name, value in (('variance_fraction', variance_fraction),
                        ('minimum_reference_variance', minimum_reference_variance)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(name + ' 必须为有限实数')
    if not 0. < variance_fraction <= 1. or minimum_reference_variance < 0.:
        raise ValueError('展开比例须在 (0,1]，参考方差门槛不能为负')

    current, target, weight = predicted.float(), reference.float(), quality.float()
    if revision == 1:
        # 只屏蔽明确无支持的位置；不改写有效标签，不让目标或置信度被训练。
        weight = weight.detach()
        selected = weight > 0.
        target = torch.where(selected, target.detach(), 0.)
        current = torch.where(selected, current, 0.)
    count = weight.sum(dim=(0, 1)).clamp_min(1.)
    mean_ref = (target * weight).sum(dim=(0, 1)) / count
    mean_pred = (current * weight).sum(dim=(0, 1)) / count
    variance_ref = ((target - mean_ref).square() * weight).sum(dim=(0, 1)) / count
    if revision == 0:
        # 运算顺序与原生产公式一致，有限 FP32 输入可逐位核对旧值/旧梯度。
        variance_pred = ((current - mean_pred).square() * weight).sum(dim=(0, 1)) / count
        deficit = (variance_fraction * variance_ref - variance_pred).clamp_min(0.)
    else:
        covariance = (((current - mean_pred) * (target - mean_ref)) * weight).sum(dim=(0, 1)) / count
        deficit = (variance_fraction * variance_ref - math.sqrt(variance_fraction) * covariance).clamp_min(0.)
    supported = (variance_ref > minimum_reference_variance).to(deficit.dtype)
    # 没有可变参考或全清空支持时返回可反传的零，而不是凭空增加状态先验。
    return (deficit * supported).sum() / supported.sum().clamp_min(1.)


# 本轮待办：实唱F0局部监督与推理一致的时长比例已实现；真实同父对照由主线执行。
def _note_groups(batch, seconds_per_frame):
    """用真实相位还原事件起点，禁止把重复同高音符或休止合并成一个音符。

    不引入人工标签。预处理的相位使用源事件时长，故即使乐句裁切仍可识别
    不完整音符。统计只依赖原batch，全部张量计算，不逐样本拉回CPU。
    """
    if (isinstance(seconds_per_frame, bool) or not isinstance(seconds_per_frame, Real)
            or not math.isfinite(seconds_per_frame) or seconds_per_frame <= 0.):
        raise ValueError('seconds_per_frame 必须为有限正秒数')
    mask = batch['frame_mask']
    duration, phase = batch['note_duration'].float(), batch['note_phase'].float()
    if mask.ndim != 2 or min(mask.shape) < 1 or mask.dtype != torch.bool:
        raise ValueError('音符监督要求非空[B,T]布尔frame_mask')
    for name in ('note_duration', 'note_phase', 'note_midi', 'note_rest'):
        if batch[name].shape != mask.shape or batch[name].device != mask.device:
            raise ValueError('音符帧字段必须与frame_mask同形同设备')
    positions = torch.arange(mask.shape[1], device=mask.device).float()[None].expand_as(phase)
    start = positions * seconds_per_frame - phase * duration
    valid = (mask & torch.isfinite(duration) & (duration > 0.) & torch.isfinite(phase)
             & (phase >= 0.) & (phase <= 1.) & torch.isfinite(batch['note_midi']))
    tolerance = max(1e-5, seconds_per_frame * 1e-3)
    same = (valid[:, 1:] & valid[:, :-1]
            & ((start[:, 1:] - start[:, :-1]).abs() <= tolerance)
            & ((duration[:, 1:] - duration[:, :-1]).abs() <= tolerance)
            & (batch['note_midi'][:, 1:] == batch['note_midi'][:, :-1])
            & (batch['note_rest'][:, 1:] == batch['note_rest'][:, :-1]))
    boundary = torch.cat((torch.ones_like(valid[:, :1]), ~same), dim=1)
    groups = torch.where(valid, boundary.long().cumsum(1), 0)
    return groups, same, valid, start, tolerance


def pitch_refinement_losses(predicted_cents, batch, *, seconds_per_frame,
                            pitch_beta=.2, delta_beta=.2, smooth_cents=None,
                            smooth_mask=None, base_slide_cents=None):
    """原实唱音分的SmoothL1和同音符相邻有声差分；单位均为100 cents。

    pitch_beta=.2 对应20 cents。差分参考来自原录音F0，不分配颤音速率、
    幅度或任何声乐标签。只有相邻两帧都通过原supervision_mask、voiced且
    非休止，并属于同一真实音符时才计量。不得跨note/清浊/padding边界。
    """
    from basics.masking import supervision_mask
    from torch.nn import functional as F
    for value in (pitch_beta, delta_beta):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0.:
            raise ValueError('音分SmoothL1 beta必须为有限正数')
    groups, same, valid_note, _, _ = _note_groups(batch, seconds_per_frame)
    if (predicted_cents.shape != groups.shape or predicted_cents.device != groups.device
            or not predicted_cents.is_floating_point()):
        raise ValueError('预测音分必须为同设备浮点[B,T]')
    target = (1200. * torch.log2(batch['f0'].detach().float().clamp_min(1.) / 440.)
              - (batch['note_midi'].detach().float() - 69.) * 100.)
    selected = supervision_mask(batch) & batch['voiced'] & ~batch['note_rest']
    decomposed = None
    if any(value is not None for value in (smooth_cents, smooth_mask, base_slide_cents)):
        if (any(value is None for value in (smooth_cents, smooth_mask, base_slide_cents))
                or any(value.shape != groups.shape or value.device != groups.device
                       for value in (smooth_cents, smooth_mask, base_slide_cents))
                or smooth_mask.dtype != torch.bool):
            raise ValueError('颤音分解必须同时传同形平滑目标、布尔支持和base+slide')
        # 同一原有声分母内替换解释方式：有周期/直音证据时不再以原相位
        # 惩罚颤音幅度。原batch和原F0保持，支持由录音观测决定并detach。
        decomposed = smooth_mask.detach() & selected
        target = torch.where(decomposed, smooth_cents.detach().float(), target)
        predicted_cents = torch.where(decomposed, base_slide_cents.float(), predicted_cents)
    # 主音高项沿用全部原有声帧，不能因音符分组证据不足而缩小其分母。
    current = torch.where(selected, predicted_cents.float(), 0.) / 100.
    target = torch.where(selected, target, 0.) / 100.
    pitch_error = F.smooth_l1_loss(current, target, beta=pitch_beta, reduction='none')
    pitch = pitch_error.sum() / selected.sum().clamp_min(1)
    both = selected[:, 1:] & selected[:, :-1]
    paired = both & same
    if decomposed is not None:
        # 平滑目标与原相位目标交界不能被当作真实F0斜率监督。
        paired = paired & (decomposed[:, 1:] == decomposed[:, :-1])
    delta_error = F.smooth_l1_loss(current.diff(dim=1), target.diff(dim=1),
                                 beta=delta_beta, reduction='none')
    delta = torch.where(paired, delta_error, 0.).sum() / paired.sum().clamp_min(1)
    metrics = {'pitch_refinement_frames': selected.sum(),
        'pitch_delta_pairs': paired.sum(), 'pitch_delta_excluded_note_pairs': (both & ~same).sum(),
        'pitch_delta_excluded_voicing_pairs': (~both).sum(),
        'pitch_note_evidence_invalid_frames': (batch['frame_mask'] & ~valid_note).sum()}
    if decomposed is not None:
        metrics['pitch_decomposed_frames'] = decomposed.sum()
        metrics['pitch_delta_excluded_decomposition_pairs'] = (
            both & same & (decomposed[:, 1:] != decomposed[:, :-1])).sum()
    return pitch, delta, metrics


def duration_note_ratio_loss(duration_logits, batch, *, seconds_per_frame, beta=.1):
    """按推理expm1权重计算音符内音素比例，原绝对log1p时长项由调用方保留。

    只接纳完整可见、至少两个token、每个token完整且仅属于该音符的事件。
    token以mel2ph的1基位置区分，绝不按重复phone词表ID合并。跨多个音符
    的元音/tie、未知归属零帧token及其相邻事件、映射缺口、截断音符均保守
    排除并计数，不能先丢掉不明token再把剩余token重新归一来伪造目标。
    各音符先平均token误差，再按音符平均，长音符不会按帧数吞没短音符。
    """
    from torch.nn import functional as F
    if isinstance(beta, bool) or not isinstance(beta, Real) or not math.isfinite(beta) or beta <= 0.:
        raise ValueError('时长比例beta必须为有限正数')
    groups, _, note_valid, start, tolerance = _note_groups(batch, seconds_per_frame)
    token_mask = batch['token_mask']
    if (duration_logits.ndim != 2 or duration_logits.shape != token_mask.shape
            or batch['token_durations'].shape != token_mask.shape
            or duration_logits.shape[0] != groups.shape[0] or min(duration_logits.shape) < 1
            or duration_logits.device != groups.device or token_mask.dtype != torch.bool
            or not duration_logits.is_floating_point()):
        raise ValueError('时长logits及原token字段必须为同设备同形[B,N]')
    b, t = groups.shape
    n = duration_logits.shape[1]
    mapping = batch['mel2ph'].long()
    if mapping.shape != groups.shape or mapping.device != groups.device:
        raise ValueError('mel2ph必须与音符帧字段同形同设备')
    index = mapping.clamp(0, n)
    tokens_valid = torch.cat((torch.zeros_like(token_mask[:, :1]), token_mask), dim=1)
    observed = note_valid & (mapping >= 1) & (mapping <= n) & tokens_valid.gather(1, index)
    group = torch.where(observed, groups, 0)
    index = torch.where(observed, index, 0)
    ones = observed.long()
    counts = torch.zeros(b, n + 1, device=groups.device, dtype=torch.long).scatter_add(1, index, ones)
    minimum = torch.full_like(counts, t + 1).scatter_reduce(1, index,
        torch.where(observed, group, t + 1), reduce='amin', include_self=True)
    maximum = torch.zeros_like(counts).scatter_reduce(1, index, group, reduce='amax', include_self=True)
    counts, minimum, maximum = counts[:, 1:], minimum[:, 1:], maximum[:, 1:]
    expected = batch['token_durations'].detach().float()
    zero = token_mask & (expected == 0.)
    # 零帧token没有事件坐标，左右相邻token所在事件也不能假定不含它。
    adjacent_zero = F.pad(zero[:, 1:], (0, 1)) | F.pad(zero[:, :-1], (1, 0))
    token_ok = (token_mask & (expected > 0.) & (counts.float() == expected)
                & (minimum == maximum) & (maximum > 0) & ~adjacent_zero)
    cross_note = token_mask & (counts > 0) & (minimum != maximum)
    frame_ok = torch.cat((torch.zeros_like(token_ok[:, :1]), token_ok), dim=1).gather(1, index)
    group_bad = torch.zeros(b, t + 1, device=groups.device).scatter_add(1, groups,
        (note_valid & (~observed | ~frame_ok)).float())
    positions = torch.arange(t, device=groups.device).long()[None].expand(b, -1)
    first = torch.full((b, t + 1), t, device=groups.device, dtype=torch.long).scatter_reduce(
        1, group, torch.where(observed, positions, t), reduce='amin', include_self=True)
    last = torch.full_like(first, -1).scatter_reduce(1, group,
        torch.where(observed, positions, -1), reduce='amax', include_self=True)
    # 在每个事件首帧取还原的源起点，完整覆盖要求首尾都在一个帧步内。
    first_safe = first.clamp(0, t - 1)
    source_start = start.gather(1, first_safe)
    source_duration = batch['note_duration'].float().gather(1, first_safe)
    complete = ((source_start >= -tolerance)
        & (first.float() * seconds_per_frame - source_start >= -tolerance)
        & (first.float() * seconds_per_frame - source_start < seconds_per_frame + tolerance)
        & (source_start + source_duration - last.float() * seconds_per_frame > -tolerance)
        & (source_start + source_duration - last.float() * seconds_per_frame <= seconds_per_frame + tolerance))
    token_group = torch.where(token_ok, maximum, 0)
    group_tokens = torch.zeros(b, t + 1, device=groups.device).scatter_add(1, token_group, token_ok.float())
    # 映射在音符内必须按token顺序单调；1,2,1之类不能解释成推理分配。
    reverse = (observed[:, 1:] & observed[:, :-1] & (groups[:, 1:] == groups[:, :-1])
               & (mapping[:, 1:] < mapping[:, :-1]))
    bad_order = torch.zeros_like(group_bad).scatter_add(1, groups[:, 1:], reverse.float())
    minimum_token = torch.full_like(first, n + 1).scatter_reduce(1, group,
        torch.where(observed, index, n + 1), reduce='amin', include_self=True)
    maximum_token = torch.zeros_like(first).scatter_reduce(1, group, index, reduce='amax', include_self=True)
    contiguous = maximum_token - minimum_token + 1 == group_tokens.long()
    selected_group = ((group_tokens >= 2.) & (group_bad == 0.) & (bad_order == 0.) & complete & contiguous)
    selected_group[:, 0] = False
    selected = token_ok & selected_group.gather(1, token_group)
    # 与NeuralSinger.predict_durations/native_score严格相同的权重变换，非softmax。
    weights = torch.expm1(duration_logits.float().clamp(0., 10.)).clamp_min(1e-4)
    weights = torch.where(selected, weights, 0.)
    truth = torch.where(selected, expected, 0.)
    sum_weights = torch.zeros_like(group_bad).scatter_add(1, token_group, weights)
    sum_truth = torch.zeros_like(group_bad).scatter_add(1, token_group, truth)
    predicted_ratio = weights / sum_weights.gather(1, token_group).clamp_min(1e-8)
    reference_ratio = truth / sum_truth.gather(1, token_group).clamp_min(1.)
    error = F.smooth_l1_loss(predicted_ratio, reference_ratio, beta=beta, reduction='none')
    per_group = torch.zeros_like(group_bad).scatter_add(1, token_group, torch.where(selected, error, 0.))
    per_group = per_group / group_tokens.clamp_min(1.)
    loss = torch.where(selected_group, per_group, 0.).sum() / selected_group.sum().clamp_min(1)
    observed_groups = torch.zeros_like(group_bad).scatter_add(1, groups, note_valid.float()) > 0.
    observed_groups[:, 0] = False
    return loss, {'duration_ratio_groups': selected_group.sum(), 'duration_ratio_tokens': selected.sum(),
        'duration_ratio_excluded_tokens': (token_mask & ~selected).sum(),
        'duration_ratio_zero_tokens': zero.sum(), 'duration_ratio_cross_note_tokens': cross_note.sum(),
        'duration_ratio_excluded_groups': (observed_groups & ~selected_group).sum(),
        'duration_ratio_incomplete_groups': (observed_groups & ~complete).sum(),
        'duration_ratio_invalid_mapping_frames': (note_valid & ~observed).sum()}
