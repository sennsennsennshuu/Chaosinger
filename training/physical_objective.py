"""v3 直接物理监督：逐轴质量、音频/谱面掩码和可审计的损失计权。

未知标签必须退出计算；先净化未监督位置再求误差，避免 NaN*0 污染反向。
统计项保持未缩放，只有 total 按配置计权一次；波形目标由训练图单独合并。
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from basics.contract import STATE_DIM, STATE_INDEX, STATE_SLICES, decode_state
from training.context import loss_frame_mask, loss_token_mask


def ramp(step, start, length):
    """以已成功更新数寻址渐入，从 start 对应的首个训练微步获得非零权重。"""
    return 0. if step < start else min(1., (step - start + 1) / max(1, length))


def _weighted(values, weight):
    """按真正有效权重归一；全未知时返回有图的零，不人为增加监督帧。"""
    weight = torch.broadcast_to(weight.to(values.dtype), values.shape)
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError('监督质量权重必须有限且非负')
    visible = weight > 0
    if not torch.isfinite(values[visible]).all():
        raise FloatingPointError('有效监督位置出现非有限预测或损失')
    safe = torch.where(visible, values, torch.zeros_like(values))
    return (safe * weight).sum() / weight.sum().clamp_min(1e-8)


def _error(prediction, target, weight):
    """在误差算子之前屏蔽未知值，保证 padding/未知标签梯度严格为零。"""
    if prediction.shape != target.shape:
        raise ValueError('预测与真实目标形状不同，禁止隐式广播标签')
    weight = torch.broadcast_to(weight.to(prediction.dtype), prediction.shape)
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError('监督质量权重必须有限且非负')
    visible = weight > 0
    if not torch.isfinite(target[visible]).all():
        raise ValueError('有效标签含 NaN/Inf，不能静默丢弃伪装为未知')
    if not torch.isfinite(prediction[visible]).all():
        raise FloatingPointError('有效预测含 NaN/Inf')
    predicted = torch.where(visible, prediction, torch.zeros_like(prediction)).float()
    expected = torch.where(visible, target, torch.zeros_like(target)).float()
    return _weighted(F.smooth_l1_loss(predicted, expected, reduction='none'), weight.float())


def oral_trajectory_loss(prediction, target, weight, window=17):
    """同句局部去均值轨迹和加权余弦；不拟合跨歌手的解剖零点。"""
    if prediction.shape != target.shape or weight.shape != target.shape:
        raise ValueError('口腔轨迹与逐轴权重必须同形')
    visible = weight > 0
    # _error 负责对有效标签/预测严格检查；未知处可保留 NaN。
    _error(prediction, target, weight)
    p = torch.where(visible, prediction, torch.zeros_like(prediction)).float()
    y = torch.where(visible, target, torch.zeros_like(target)).float()
    w = weight.float().transpose(1, 2)

    def centered(value):
        value = value.transpose(1, 2)
        numerator = F.avg_pool1d(value * w, window, 1, window // 2)
        denominator = F.avg_pool1d(w, window, 1, window // 2).clamp_min(1e-8)
        return (value - numerator / denominator).transpose(1, 2)

    p, y = centered(p), centered(y)
    local = _error(p, y, weight)
    p, y = p * weight.sqrt(), y * weight.sqrt()
    pn, yn = p.square().sum(1), y.square().sum(1)
    direction = 1. - (p * y).sum(1) / (pn * yn + 1e-12).sqrt()
    # 真直音/稳态轨迹不定义方向，不对其施加虚假的余弦目标。
    return local + _weighted(direction, (yn > 1e-8).to(direction.dtype))



def oral_gain_decoupling_loss(output, batch):
    """固定构音、音高下监督录音增益响应，不约束原始总体相关系数。

    在自然对数 Mel 中，正增益对应每个未截底频带加同一 log_gain。
    第一项监督真实目标的增益副本；第二项约束同一实例的条件增益响应，
    基准预测 detach 防止双方共同漂移来投机降低差值。原 Mel 监督继续
    提供绝对锚点，且未对其它原始样本的力度/共振峰关系强行去相关。
    """
    from modules.neural.oral_gain import MEL_LOG_FLOOR
    pair = output['oral_gain']
    prediction, reference, expected = pair['mel'], output['mel'], batch['mel']
    if prediction.shape != reference.shape or prediction.shape != expected.shape:
        raise ValueError('D 成对 Mel 必须和原预测及录音目标同形')
    shift = pair['log_gain']
    if shift.shape != (prediction.shape[0], 1, 1) or not torch.isfinite(shift).all():
        raise ValueError('D 逐句 log_gain 必须为有限 [B,1,1]')
    mask = loss_frame_mask(batch) & batch.get('audio_frame_mask', batch['frame_mask'])
    # 只监督真实音频、可靠口腔/RMS 和远离声码器 log 截底的频带。
    # 先净化未知目标再做算术，不能依靠 NaN*0 恰好为零。
    supported = pair['weight'] * mask
    visible = (supported > 0)[..., None]
    safe_target = torch.where(visible, expected, torch.zeros_like(expected)).float()
    bands = visible & (safe_target > MEL_LOG_FLOOR + shift.abs() + .05)
    weight = supported[..., None] * bands
    shifted_target = safe_target + shift
    supervised = _error(prediction, shifted_target, weight)
    response = _error(prediction - reference.detach(), shift.expand_as(prediction), weight)
    return .5 * (supervised + response)


def supervised_objectives(output, batch, config, step=0):
    """返回未缩放分项和唯一 total；状态、宏观包络各用真实逐轴 mask。"""
    state = output.get('state', output.get('code'))
    mask = loss_frame_mask(batch)
    if (state is None or state.shape != (*mask.shape, STATE_DIM) or mask.dtype != torch.bool
            or batch['state_target'].shape != state.shape or batch['state_weight'].shape != state.shape):
        raise ValueError('训练需要同形 [B,T,32] v3 状态及 bool 时轴，拒绝旧状态混载')
    target = batch['state_target']
    weight = batch['state_weight'] * mask[..., None]
    groups = {'pitch': STATE_SLICES['pitch'], 'voicing': slice(4, 6), 'periodicity': slice(6, 7),
        'vibrato': STATE_SLICES['vibrato'], 'glottal': STATE_SLICES['egg'], 'hf_energy': slice(10, 18),
        'onset': STATE_SLICES['onset'], 'dynamics': STATE_SLICES['dynamics'],
        'oral_projection': STATE_SLICES['oral_projection']}
    terms = {}
    if config.task == 'variance':
        terms = {name: _error(state[..., selection], target[..., selection], weight[..., selection])
                 for name, selection in groups.items()}
        oral = STATE_SLICES['oral_projection']
        terms['oral_trajectory'] = oral_trajectory_loss(state[..., oral], target[..., oral], weight[..., oral])
        if 'voiced_logits' in output:
            index = STATE_INDEX['voiced']
            visible = weight[..., index] > 0
            logits = torch.where(visible, output['voiced_logits'], torch.zeros_like(output['voiced_logits'])).float()
            expected = torch.where(visible, target[..., index], torch.zeros_like(target[..., index])).float()
            # 直接解码这一轴，不能对完整 NaN 状态填中性值后制造其它轴的真值。
            expected = (expected + 1.) * .5
            terms['voicing'] += _weighted(F.binary_cross_entropy_with_logits(logits, expected, reduction='none'),
                                          weight[..., index])
        if 'oral_polarity_logits' in output:
            logits = output['oral_polarity_logits']
            labels = batch['oral_polarity']
            oral_weight = batch['oral_polarity_weight'] * mask[..., None]
            if 'oral_polarity_mask' in batch:
                oral_weight = oral_weight * batch['oral_polarity_mask']
            visible = oral_weight > 0
            if logits.shape != (*labels.shape, 3) or labels.shape != (*mask.shape, 4):
                raise ValueError('极性 logits 必须为 [B,T,4,3]')
            if (not torch.isfinite(labels[visible]).all() or not torch.isin(labels[visible],
                    labels.new_tensor([-1, 0, 1])).all()):
                raise ValueError('有效极性标签只允许 -1/0/+1')
            safe_labels = torch.where(visible, labels, torch.zeros_like(labels)).long() + 1
            safe_logits = torch.where(visible[..., None], logits, torch.zeros_like(logits)).float()
            ce = F.cross_entropy(safe_logits.reshape(-1, 3), safe_labels.reshape(-1), reduction='none').reshape_as(labels)
            terms['oral_polarity'] = _weighted(ce, oral_weight)
        if 'log_duration' in output:
            duration_mask = loss_token_mask(batch)
            terms['duration'] = _error(output['log_duration'], torch.log1p(torch.where(duration_mask, batch['token_durations'], 0.).float()),
                                       duration_mask.float())
    elif config.task == 'acoustic':
        acoustic_mask = mask & batch.get('audio_frame_mask', mask)
        terms['mel'] = _error(output['mel'], batch['mel'], acoustic_mask[..., None])
        if 'oral_gain' in output:
            terms['oral_gain_decoupling'] = oral_gain_decoupling_loss(output, batch)
        if 'macro_env' in output:
            macro = batch['macro_env']
            macro_weight = batch.get('macro_weight', torch.ones_like(macro)) * acoustic_mask[..., None]
            if 'macro_mask' in batch:
                macro_weight = macro_weight * batch['macro_mask']
            terms['macro_envelope'] = _error(output['macro_env'], macro, macro_weight)
            # 两端均为真实支持帧，未知/断句边界不能制造时间差分标签。
            pair_weight = torch.minimum(macro_weight[:, 1:], macro_weight[:, :-1])
            p = torch.where(macro_weight > 0, output['macro_env'], torch.zeros_like(output['macro_env']))
            y = torch.where(macro_weight > 0, macro, torch.zeros_like(macro))
            terms['macro_difference'] = _error(p[:, 1:] - p[:, :-1], y[:, 1:] - y[:, :-1], pair_weight)
        if 'flow_loss' in output:
            terms['flow'] = output['flow_loss'] * ramp(step, config.loss.flow_start_step, config.loss.flow_warmup_steps)
    else:
        raise ValueError('v3 仅支持 variance/acoustic')
    total = torch.where(torch.isfinite(state), state, torch.zeros_like(state)).mul(0).sum()
    for name, value in terms.items():
        if not hasattr(config.loss, name):
            raise ValueError(f'损失 {name} 缺少显式配置权重')
        total = total + getattr(config.loss, name) * value
    return {'total': total, **terms}
