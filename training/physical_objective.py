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


def _aligned(value, reference, name, *, boolean=False):
    """在 where 之前检查时轴，防止前窗的单帧或单音素被复制到整句。"""
    if (not isinstance(value, torch.Tensor) or value.shape != reference.shape
            or value.device != reference.device or (boolean and value.dtype != torch.bool)):
        kind = '布尔掩码' if boolean else '张量'
        raise ValueError(f'{name} 必须为同形同设备的{kind}，禁止广播')
    return value


def _variance_weights(batch, mask):
    """先排除 G 前窗、音频缺口及显式未知轴，再用原始质量合成音高和差分。"""
    quality = batch['state_weight']
    support = mask[..., None]
    if 'state_mask' in batch:
        support = support & _aligned(batch['state_mask'], quality, 'state_mask', boolean=True)
    # where 产生独立张量，以下按轴清零不会改写缓存或同批验证使用的原始质量。
    weight = torch.where(support, quality, 0.)
    if 'f0_mask' in batch:
        missing = ~_aligned(batch['f0_mask'], mask, 'f0_mask', boolean=True)
        # 这些标签都由实测 F0 派生。清浊、周期性和非音高起音量有各自的质量。
        for group in ('pitch', 'vibrato'):
            weight[..., STATE_SLICES[group]].masked_fill_(missing[..., None], 0.)
        weight[..., STATE_INDEX['onset_glide_cents']].masked_fill_(missing, 0.)
    return weight


def duration_losses(log_frames, batch):
    """Log MSE 以有效音素为单位；比例误差以完整的多音素字词为单位。

    比例只在各自句内 scatter，不建 [B,N,N] 矩阵。分子为预测帧数，分母
    必须是本组自己的预测总长；真实帧只构造监督，绝不作为模型输入。
    """
    mask = loss_token_mask(batch)
    target = _aligned(batch['token_durations'], mask, 'token_durations')
    pred = torch.where(mask, _aligned(log_frames, mask, 'log_duration'), 0.).float()
    frames = torch.where(mask, target, 0.).float()
    if (frames < 0.).any():
        raise ValueError('有效音素时长不能为负数')
    base = _weighted((pred - torch.log1p(frames)).square(), mask)
    if 'duration_score' not in batch:
        # 无分组证据的旧样本只计算基础项，不能假定整句话是一个字。
        return base, base * 0.
    score = batch['duration_score']
    if score.shape != (*mask.shape, 5) or score.device != mask.device:
        raise ValueError('分组谱面必须与音素轴对齐')
    start, end = score[..., 0] == 1., score[..., 1] == 1.
    group = start.long().cumsum(1)

    def grouped(x):
        return x.new_zeros((x.size(0), x.size(1) + 1)).scatter_add_(1, group, x)

    # 单音素、无有效帧、前文、截断或部分屏蔽的组不参与比例分母。
    count = grouped(mask.float())
    complete = ((count >= 2) & (grouped((start & mask).float()) == 1)
                & (grouped((end & mask).float()) == 1)
                & (grouped(((batch['tokens'] != 0) & ~mask).float()) == 0))
    estimate = torch.expm1(pred.clamp(0., 10.)).clamp_min(1e-4) * mask
    actual = grouped(frames)
    predicted = grouped(estimate)
    delta = (estimate / predicted.gather(1, group).clamp_min(1e-4)
             - frames / actual.gather(1, group).clamp_min(1e-8))
    ratio = _weighted(grouped(delta.square()) / count.clamp_min(1.), complete & (actual > 0.))
    return base, ratio


def _weighted(values, weight):
    """按真正有效权重归一；全未知时返回有图的零，不人为增加监督帧。"""
    weight = torch.broadcast_to(weight.to(values.dtype), values.shape)
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError('监督质量权重必须有限且非负')
    visible = weight > 0
    if not torch.isfinite(values[visible]).all():
        raise FloatingPointError('有效监督位置出现非有限预测或损失')
    safe = torch.where(visible, values, torch.zeros_like(values))
    # 总质量不足 1 时先放大权重，避免极小质量使乘积下溢或反传倒数溢出。
    # 大于等于 1 时仍先求和再除，避免逐项舍入。两段除数之积等于真实总质量，
    # 仅全未知时用 1 兜底，此时权重和梯度均严格为零。
    mass = weight.sum()
    small = torch.where((mass > 0.) & (mass < 1.), mass, 1.)
    return (safe * (weight / small)).sum() / mass.clamp_min(1.)


def _error(prediction, target, weight, *, local_scale=None):
    """在误差算子之前屏蔽未知值，保证 padding/未知标签梯度严格为零。"""
    if prediction.shape != target.shape:
        raise ValueError('预测与真实目标形状不同，禁止隐式广播标签')
    # 质量随 FP32 误差累计；先转到模型半精度会把小正质量舍入成未知。
    weight = torch.broadcast_to(weight.float(), prediction.shape)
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
    return _weighted(error, weight)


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


def _energy_trajectory_loss(state, target, weight, batch):
    """用各组自己的物理尺度学习力度和频带轮廓，避免把契约全量程用作误差容限。

    状态编码仍为 [-1,1]，连续质量仅用于归一。RMS 在 3 dB、频带在 5 dB
    附近从二次平滑过渡为线性，限制远端静音和偶然爆音对共享干线的影响。
    """
    rms, ring = STATE_INDEX['dyn_log_rms'], STATE_INDEX['dyn_sf_ring']
    axes = (rms, ring, *range(STATE_SLICES['hf_harmonic'].start, STATE_SLICES['hf_aperiodic'].stop))
    w = weight[..., axes].float()
    # 逐轴质量、有效标签、预测的有限性已经由原物理逐点损失验证。
    visible = w > 0
    e = (torch.where(visible, state[..., axes], 0.).float()
         - torch.where(visible, target[..., axes], 0.).float())
    # dB 尺度按状态仿射半径折算。力度为自然对数幅度，不能当成 dB 直接相减。
    beta = e.new_tensor((3. * math.log(10.) / 160., 5. / 60., *([5. / 70.] * 8)))

    def robust(delta):
        absolute = delta.abs()
        inner = torch.minimum(absolute, beta)
        return (absolute - inner) + .5 * inner.square() / beta

    def groups(error, quality):
        # 直接把八个 HF 轴的质量相加；不能让某个只有极少可靠观测的频带
        # 与覆盖整句的频带具有相同话语权。按组三路归一，不额外同步 CUDA。
        def reduce(x):
            sums = x.sum((0, 1))
            return torch.cat((sums[:2], sums[2:].sum().view(1)))
        mass = reduce(quality)
        small = torch.where((mass > 0.) & (mass < 1.), mass, 1.)
        divisor = torch.cat((small[:2], small[2:].expand(8)))
        return reduce(error * (quality / divisor)) / mass.clamp_min(1.)

    # 对真实清浊或音素切换赋予额外关注；上文、缺口、不同句子不产生相邻对。
    pair = torch.minimum(w[:, 1:], w[:, :-1])
    edge = torch.zeros_like(pair[..., 0], dtype=torch.bool)
    if 'mel2ph' in batch:
        phones = _aligned(batch['mel2ph'], batch['frame_mask'], 'mel2ph')
        known = phones > 0
        if 'phone_mask' in batch:
            known = known & _aligned(batch['phone_mask'], known, 'phone_mask', boolean=True)
        edge = (phones[:, 1:] != phones[:, :-1]) & known[:, 1:] & known[:, :-1]
    if 'voiced' in batch:
        known = weight[..., STATE_INDEX['voiced']] > 0
        uv = _aligned(batch['voiced'], known, 'voiced', boolean=True)
        if 'voiced_mask' in batch:
            known = known & _aligned(batch['voiced_mask'], known, 'voiced_mask', boolean=True)
        edge = edge | ((uv[:, 1:] != uv[:, :-1]) & known[:, 1:] & known[:, :-1])
    point = groups(robust(e), w)
    motion = groups(robust(e[:, 1:] - e[:, :-1]), pair * (1. + edge[..., None].float()))
    amplitude, resonance, hf = (point + .5 * motion).unbind()
    return .75 * amplitude + .25 * resonance, hf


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
    # 前窗、休止和未知谱面在除法之前净化；长音中段裁剪仍使用原始相位和时长。
    phase = torch.where(valid, phase, 0.).float()
    duration = torch.where(valid, duration, 1.).float()
    # 在缓存相位域直接比较两端。若先做 (1-phase)*duration，长音会把接近 1
    # 的相位舍入误差放大，恰好在收尾 150ms 的帧可能落到窗外。
    extent = (seconds + 1.e-7) / duration
    edge = valid & ((phase <= extent) | (phase >= 1. - extent))
    return torch.where(edge, factor, scale)


def _pitch_trajectory_loss(state, target, weight, batch, loss, *, f0_continuous=None):
    """base+transition 共同构成去颤音音高；不对任意分解各自追加滑腔压力。

    两轴编码半径分别是 1200/2400 cents，必须先按契约还原再相加。
    共同轨迹沿用 base 的 1200 cents 归一尺度；F0、颤音仍独立按 1x
    监督。共同质量取两轴最小值，任一分量未知时不制造合成标签。
    """
    axes = (STATE_INDEX['base_cents'], STATE_INDEX['transition_cents'])
    # 必须在最小值归并前检查两轴；min(+Inf, 有限质量) 会吞掉损坏的输入。
    quality = weight[..., STATE_SLICES['pitch']]
    if not torch.isfinite(quality).all() or (quality < 0).any():
        raise ValueError('音高各轴监督质量权重必须有限且非负')
    joint_weight = torch.minimum(weight[..., axes[0]], weight[..., axes[1]])
    visible = joint_weight > 0
    fields = [STATE_FIELDS[index] for index in axes]
    unit = .5 * (fields[0].upper - fields[0].lower)

    def trajectory(value):
        parts = []
        for index, field in zip(axes, fields):
            safe = torch.where(visible, value[..., index], 0.).float()
            # 先化简契约的仿射变换。两轴中心均为零，倍率恰为 1 和 2，
            # 避免先加 1 再减去大偏移，导致等量反向音分无法精确抵消。
            radius = .5 * (field.upper - field.lower)
            center = .5 * (field.upper + field.lower)
            parts.append(safe * (radius / unit) + center / unit)
        return parts[0] + parts[1]

    f0, vibrato = STATE_INDEX['f0'], STATE_INDEX['vibrato_cents']
    edge = _glide_edge_scale(batch, visible, loss)
    predicted_f0, f0_weight = state[..., f0], weight[..., f0]
    if f0_continuous is not None:
        # 模型导出的 F0 已按预测清浊硬置零。训练用门控前的 Hz，避免漏判清音
        # 时只有常数损失、音高头得不到梯度。无谱面或休止处不能把占位 MIDI
        # 换算出的频率当作实唱音高。仅传状态的旧调用仍沿用契约编码。
        hz = _aligned(f0_continuous, predicted_f0, 'f0_continuous')
        if 'note_rest' in batch:
            pitched = batch.get('note_mask', batch['frame_mask']) & ~batch['note_rest']
            f0_weight = torch.where(pitched, f0_weight, 0.)
        hz = torch.where(f0_weight > 0, hz, 0.).float()
        field = STATE_FIELDS[f0]
        predicted_f0 = 2. * (hz - field.lower) / (field.upper - field.lower) - 1.
    p = torch.stack((predicted_f0, trajectory(state), state[..., vibrato]), -1)
    y = torch.stack((target[..., f0], trajectory(target), target[..., vibrato]), -1)
    w = torch.stack((f0_weight, joint_weight, weight[..., vibrato]), -1)
    scale = torch.stack((torch.ones_like(edge), edge, torch.ones_like(edge)), -1)
    return _error(p, y, w, local_scale=scale)


def _sung_pitch_loss(frequency, target, weight, batch):
    """在可确认谱面和录音 F0 的位置，约束实际送给声码器的总音高。

    基础项保持 H.2 对去颤音轨迹的监督。这里不规定每个音符应有的颤音量；
    先用实测 F0 合成一个相对音准目标，再让三种音分贡献自行分配梯度。
    在对数频率上一个八度为 1，35 音分外线性计费，避免少量错八度主导。
    """
    known = batch['frame_mask']
    if 'note_mask' in batch:
        known = known & _aligned(batch['note_mask'], known, 'note_mask', boolean=True)
    if 'note_rest' in batch:
        known = known & ~_aligned(batch['note_rest'], known, 'note_rest', boolean=True)
    f0 = STATE_INDEX['f0']
    quality = torch.where(known, weight[..., f0], 0.).float()
    # 只在去颤音分解可用时给原来的分解项补充闭环。缺谱面只沿用已有 Hz 项。
    for name in ('base_cents', 'transition_cents'):
        quality = torch.minimum(quality, weight[..., STATE_INDEX[name]].float())
    visible = quality > 0.
    field = STATE_FIELDS[f0]
    encoded = torch.where(visible, target[..., f0], 0.).float()
    expected = (encoded + 1.) * (.5 * (field.upper - field.lower)) + field.lower
    hz = torch.where(visible, _aligned(frequency, known, 'f0_continuous'), 1.).float()
    if (visible & ((expected <= 0.) | (hz <= 0.))).any():
        raise ValueError('可信连续音高必须为正频率')
    error = torch.log2(hz / torch.where(visible, expected, 1.))
    point = F.smooth_l1_loss(error, torch.zeros_like(error), beta=35. / 1200., reduction='none')
    return _weighted(point, quality)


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
    groups = {'voicing': slice(4, 6), 'periodicity': slice(6, 7),
        'vibrato': STATE_SLICES['vibrato'], 'glottal': STATE_SLICES['egg'], 'hf_energy': slice(10, 18),
        'onset': STATE_SLICES['onset'], 'dynamics': STATE_SLICES['dynamics'],
        'oral_projection': STATE_SLICES['oral_projection']}
    terms = {}
    if config.task == 'variance':
        weight = _variance_weights(batch, mask)
        terms = {name: _error(state[..., selection], target[..., selection], weight[..., selection])
                 for name, selection in groups.items()}
        # 基础项保留对全量程、速度和远端异常的约束；新项共用原分支
        # 权重，精调切换数据时不改变配方，不新增配置或模型状态字段。
        envelope, spectrum = _energy_trajectory_loss(state, target, weight, batch)
        terms['dynamics'] = terms['dynamics'] + envelope
        terms['hf_energy'] = terms['hf_energy'] + spectrum
        terms['pitch'] = _pitch_trajectory_loss(state, target, weight, batch, config.loss,
                                                 f0_continuous=output.get('f0_continuous'))
        if 'f0_continuous' in output:
            terms['pitch'] = terms['pitch'] + _sung_pitch_loss(
                output['f0_continuous'], target, weight, batch)
        terms['state_coupling_diff'] = state_coupling_difference_loss(state, target, weight)
        oral = STATE_SLICES['oral_projection']
        terms['oral_trajectory'] = oral_trajectory_loss(state[..., oral], target[..., oral], weight[..., oral])
        if 'voiced_logits' in output:
            index = STATE_INDEX['voiced']
            visible = weight[..., index] > 0
            logits = _aligned(output['voiced_logits'], mask, 'voiced_logits')
            logits = torch.where(visible, logits, 0.).float()
            expected = torch.where(visible, target[..., index], torch.zeros_like(target[..., index])).float()
            # 直接解码这一轴，不能对完整 NaN 状态填中性值后制造其它轴的真值。
            expected = (expected + 1.) * .5
            terms['voicing'] += _weighted(F.binary_cross_entropy_with_logits(logits, expected, reduction='none'),
                                          weight[..., index])
        if 'oral_polarity_logits' in output:
            logits = output['oral_polarity_logits']
            labels = batch['oral_polarity']
            if logits.shape != (*labels.shape, 3) or labels.shape != (*mask.shape, 4):
                raise ValueError('极性 logits 必须为 [B,T,4,3]')
            oral_weight = _aligned(batch['oral_polarity_weight'], labels, 'oral_polarity_weight')
            oral_support = mask[..., None]
            if 'oral_polarity_mask' in batch:
                oral_support = oral_support & _aligned(batch['oral_polarity_mask'], labels,
                                                        'oral_polarity_mask', boolean=True)
            oral_weight = torch.where(oral_support, oral_weight, 0.)
            visible = oral_weight > 0
            if (not torch.isfinite(labels[visible]).all() or not torch.isin(labels[visible],
                    labels.new_tensor([-1, 0, 1])).all()):
                raise ValueError('有效极性标签只允许 -1/0/+1')
            safe_labels = torch.where(visible, labels, torch.zeros_like(labels)).long() + 1
            safe_logits = torch.where(visible[..., None], logits, torch.zeros_like(logits)).float()
            ce = F.cross_entropy(safe_logits.reshape(-1, 3), safe_labels.reshape(-1), reduction='none').reshape_as(labels)
            terms['oral_polarity'] = _weighted(ce, oral_weight)
        if 'log_duration' in output:
            log_mse, ratio_mse = duration_losses(output['log_duration'], batch)
            # 两个子项共用原 duration 权重；总损失仅在下方统一计权一次。
            terms['duration'] = log_mse + ratio_mse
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
