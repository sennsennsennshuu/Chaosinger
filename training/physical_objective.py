"""v3 直接物理监督：逐轴质量、音频/谱面掩码和可审计的损失计权。

未知标签必须退出计算；先净化未监督位置再求误差，避免 NaN*0 污染反向。
统计项保持未缩放，只有 total 按配置计权一次；波形目标由训练图单独合并。
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from basics.contract import STATE_DIM, STATE_FIELDS, STATE_INDEX, STATE_SLICES
from training.context import loss_frame_mask, loss_token_mask


def ramp(step, start, length):
    """以已成功更新数寻址渐入，从 start 对应的首个训练微步获得非零权重。"""
    return 0. if step < start else min(1., (step - start + 1) / max(1, length))


def _audio_supervision_mask(batch):
    """音频派生监督共用三重交集；谱面时长仍使用独立的 token 掩码。

    真实音频缺口不能因谱面仍存在或逐轴质量残留为正而升级成真值。显式验证
    类型、形状与设备，拒绝 [B,1] 广播、浮点掩码及 NaN 转 bool 等隐式修补。
    """
    mask = loss_frame_mask(batch)
    audio = batch.get('audio_frame_mask', batch['frame_mask'])
    if (not isinstance(audio, torch.Tensor) or audio.dtype != torch.bool
            or audio.ndim != 2 or audio.shape != mask.shape or audio.device != mask.device):
        raise ValueError('audio_frame_mask 必须与 frame_mask 同设备同形的 bool[B,T]')
    return mask & audio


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


def _error(prediction, target, weight, *, local_scale=None):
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
    error = F.smooth_l1_loss(predicted, expected, reduction='none')
    if local_scale is not None:
        # 局部倍率只放大误差，分母仍是原始质量；全边缘小批也必须真实放大 1.5 倍。
        local_scale = torch.broadcast_to(local_scale.float(), error.shape)
        if not torch.isfinite(local_scale).all() or (local_scale < 0).any():
            raise ValueError('局部损失倍率必须有限且非负')
        error = error * local_scale
    return _weighted(error, weight.float())


# H.2 只监督这 11 维的同步变化；使用契约具名索引，不能混入 dyn_velocity 等轴。
_COUPLING_AXES = (STATE_INDEX['egg_contact_quotient'], STATE_INDEX['dyn_log_rms'],
    STATE_INDEX['dyn_sf_ring'], *range(STATE_SLICES['hf_harmonic'].start,
    STATE_SLICES['hf_harmonic'].stop), *range(STATE_SLICES['hf_aperiodic'].start,
    STATE_SLICES['hf_aperiodic'].stop))


def state_coupling_difference_loss(prediction, target, weight):
    """在现有归一化状态域内监督相邻差分，不添加固定强弱或唱法目标。

    weight 已合并 loss_frame_mask；逐轴双端质量取最小值，不跨样本、
    未知帧或前窗边界。先按有效帧对净化两端再减，避免 NaN/Inf 进入图。
    """
    if (prediction.ndim != 3 or prediction.shape[-1] != STATE_DIM
            or target.shape != prediction.shape or weight.shape != prediction.shape):
        raise ValueError('物理耦合差分需要同形 [B,T,32] 状态及逐轴质量')
    p, y, w = (value[..., _COUPLING_AXES] for value in (prediction, target, weight))
    if not torch.isfinite(w).all() or (w < 0).any():
        raise ValueError('监督质量权重必须有限且非负')
    pair_weight = torch.minimum(w[:, 1:], w[:, :-1])
    visible = pair_weight > 0
    # 先转 FP32 再求差；半精度输入不能先发生差分溢出或精度损失。
    p0 = torch.where(visible, p[:, :-1], 0.).float()
    p1 = torch.where(visible, p[:, 1:], 0.).float()
    y0 = torch.where(visible, y[:, :-1], 0.).float()
    y1 = torch.where(visible, y[:, 1:], 0.).float()
    return _error(p1 - p0, y1 - y0, pair_weight)


def _glide_edge_scale(batch, mask, loss):
    """由源音符相位/完整时长判断 150ms 边缘，不把裁剪起止当成音符边界。"""
    factor, seconds = float(loss.glide_edge_weight), float(loss.glide_edge_seconds)
    if not math.isfinite(factor) or factor < 1. or not math.isfinite(seconds) or seconds < 0.:
        raise ValueError('滑腔边缘倍率必须有限且 >=1，窗口秒数必须有限且 >=0')
    scale = torch.ones_like(mask, dtype=torch.float32)
    fields = ('note_phase', 'note_duration', 'note_rest')
    if not any(name in batch for name in fields):
        # 仅有状态的旧调用没有可证实边界，保持 1x；生产 batch 已要求三项谱面字段。
        return scale
    if not all(name in batch for name in fields):
        raise ValueError('滑腔边缘需要完整 note_phase/note_duration/note_rest')
    phase, duration, rest = (batch[name] for name in fields)
    note_mask = batch.get('note_mask', batch['frame_mask'])
    if (any(value.shape != mask.shape or value.device != mask.device
            for value in (phase, duration, rest, note_mask))
            or rest.dtype != torch.bool or note_mask.dtype != torch.bool):
        raise ValueError('滑腔谱面字段必须同形同设备，note_rest/note_mask 必须为 bool')
    valid = mask & note_mask & ~rest
    if (not torch.isfinite(phase[valid]).all() or not torch.isfinite(duration[valid]).all()
            or ((phase[valid] < 0.) | (phase[valid] > 1.)).any()
            or (duration[valid] <= 0.).any()):
        raise ValueError('有效有声音符需有限的 [0,1] 相位及正时长')
    # 前窗、休止和未知谱面在乘法之前净化；长音中段裁剪仍使用原始相位和时长。
    phase = torch.where(valid, phase, 0.).float()
    duration = torch.where(valid, duration, 0.).float()
    distance = torch.minimum(phase, 1. - phase) * duration
    # 只容纳 FP32 边界舍入，不把窗口取整为帧而额外扩张 150ms。
    edge = valid & (distance <= seconds + 1.e-7)
    return torch.where(edge, factor, scale)


def _pitch_trajectory_loss(state, target, weight, batch, loss):
    """base+transition 共同构成去颤音音高；不对任意分解各自追加滑腔压力。

    两轴编码半径分别是 1200/2400 cents，必须先按契约还原再相加。
    共同轨迹沿用 base 的 1200 cents 归一尺度；F0、颤音仍独立按 1x
    监督。共同质量取两轴最小值，任一分量未知时不制造合成标签。
    """
    axes = (STATE_INDEX['base_cents'], STATE_INDEX['transition_cents'])
    joint_weight = torch.minimum(weight[..., axes[0]], weight[..., axes[1]])
    visible = joint_weight > 0
    fields = [STATE_FIELDS[index] for index in axes]
    unit = .5 * (fields[0].upper - fields[0].lower)

    def trajectory(value):
        parts = []
        for index, field in zip(axes, fields):
            safe = torch.where(visible, value[..., index], 0.).float()
            parts.append(((safe + 1.) * (.5 * (field.upper - field.lower)) + field.lower) / unit)
        return parts[0] + parts[1]

    f0, vibrato = STATE_INDEX['f0'], STATE_INDEX['vibrato_cents']
    p = torch.stack((state[..., f0], trajectory(state), state[..., vibrato]), -1)
    y = torch.stack((target[..., f0], trajectory(target), target[..., vibrato]), -1)
    w = torch.stack((weight[..., f0], joint_weight, weight[..., vibrato]), -1)
    edge = _glide_edge_scale(batch, visible, loss)
    scale = torch.stack((torch.ones_like(edge), edge, torch.ones_like(edge)), -1)
    return _error(p, y, w, local_scale=scale)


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
    mask = _audio_supervision_mask(batch)
    # 只监督真实音频、可靠口腔/RMS 和远离声码器 log 截底的频带。
    # 先净化未知目标再做算术，不能依靠 NaN*0 恰好为零。
    supported = torch.where(mask, pair['weight'], 0.)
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
    mask = _audio_supervision_mask(batch)
    if (state is None or state.shape != (*mask.shape, STATE_DIM) or mask.dtype != torch.bool
            or batch['state_target'].shape != state.shape or batch['state_weight'].shape != state.shape):
        raise ValueError('训练需要同形 [B,T,32] v3 状态及 bool 时轴，拒绝旧状态混载')
    target = batch['state_target']
    # 前窗、padding 及音频缺口的标签/质量都允许未知；不能用 NaN*0 清理。
    # VAR 全部状态轴（含 H.2 差分与滑腔）都是音频派生标签，统一受此交集约束。
    weight = torch.where(mask[..., None], batch['state_weight'], 0.)
    groups = {'voicing': slice(4, 6), 'periodicity': slice(6, 7),
        'vibrato': STATE_SLICES['vibrato'], 'glottal': STATE_SLICES['egg'], 'hf_energy': slice(10, 18),
        'onset': STATE_SLICES['onset'], 'dynamics': STATE_SLICES['dynamics'],
        'oral_projection': STATE_SLICES['oral_projection']}
    terms = {}
    if config.task == 'variance':
        terms = {name: _error(state[..., selection], target[..., selection], weight[..., selection])
                 for name, selection in groups.items()}
        terms['pitch'] = _pitch_trajectory_loss(state, target, weight, batch, config.loss)
        terms['state_coupling_diff'] = state_coupling_difference_loss(state, target, weight)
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
            oral_weight = torch.where(mask[..., None], batch['oral_polarity_weight'], 0.)
            if 'oral_polarity_mask' in batch:
                oral_weight = torch.where(batch['oral_polarity_mask'], oral_weight, 0.)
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
        acoustic_mask = mask
        terms['mel'] = _error(output['mel'], batch['mel'], acoustic_mask[..., None])
        if 'oral_gain' in output:
            terms['oral_gain_decoupling'] = oral_gain_decoupling_loss(output, batch)
        if 'macro_env' in output:
            macro = batch['macro_env']
            macro_weight = torch.where(acoustic_mask[..., None],
                batch.get('macro_weight', torch.ones_like(macro)), 0.)
            if 'macro_mask' in batch:
                macro_weight = torch.where(batch['macro_mask'], macro_weight, 0.)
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
