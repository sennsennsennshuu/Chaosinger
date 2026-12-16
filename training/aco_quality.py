"""两阶段共用的配对监督：音高对齐、整批谱形与真实八步终点；推理不读取标签。"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from basics.contract import STATE_INDEX
from training.context import loss_frame_mask
from training.physical_objective import ramp
from training.waveform_losses import weighted_mean


def aligned_condition(batch, *, stage, validation, align_rows=None):
    """保持教师的音色/力度条件，在可测的目标句上把载波与监督谐波对齐。

    同一个音高偏差到了第十几次谐波可能已经超过半个谐波间隔。
    如果载波跟着教师、Mel 和谷底跟着录音，正确的峰会被当成噪声训练掉。
    训练时使用录音的音高和清浊，未测帧与只读前窗保留上游选择。
    """
    if validation:
        return batch
    visible = loss_frame_mask(batch) & batch.get('audio_frame_mask', batch['frame_mask'])
    if align_rows is not None:
        # 按整句选择输入源，不在一个音素内部反复切换。逐帧混合会制造假的音高台阶。
        if (align_rows.dtype != torch.bool or align_rows.shape != visible.shape[:1]
                or align_rows.device != visible.device):
            raise ValueError('音高对齐选择必须为同设备 bool[B]')
        visible = visible & align_rows[:, None]
    weight = batch['state_weight']
    known = weight[..., :5] > 0
    if 'state_mask' in batch:
        known = known & batch['state_mask'][..., :5]
    f0, voiced = batch['f0'], batch['voiced']
    uv_ok = known[..., STATE_INDEX['voiced']]
    if 'voiced_mask' in batch:
        uv_ok = uv_ok & batch['voiced_mask']
    pitch_ok = known[..., STATE_INDEX['f0']] & torch.isfinite(f0) & (f0 >= 40.) & (f0 <= 4000.)
    if 'f0_mask' in batch:
        pitch_ok = pitch_ok & batch['f0_mask']
    # 清音没有可测的基频。只要清浊已知就能关断载波；未知有声帧不能补成清音。
    use = visible & uv_ok & (~voiced | pitch_ok)
    pitch = torch.where(use, torch.where(voiced, f0, 0.), batch['condition_f0'])
    uv = torch.where(use, voiced, batch['condition_voiced'])
    state = batch['condition_state']
    # 不把缺测音分分解的占位值当成标签。清音 F0 的物理零在编码域为 -1。
    cents = torch.where(known[..., 1:4], batch['state_target'][..., 1:4], state[..., 1:4])
    head = torch.cat(((pitch / 2000. - 1.)[..., None], cents,
                      (uv.to(state.dtype) * 2. - 1.)[..., None]), -1)
    aligned = torch.cat((torch.where(use[..., None], head, state[..., :5]), state[..., 5:]), -1)
    return {**batch, 'condition_f0': pitch, 'condition_voiced': uv, 'condition_state': aligned}


def _boundaries(batch, visible):
    """只有真实双端证据才允许加强边界，缺失轴不当作零或清音。"""
    known = batch['state_weight'][..., STATE_INDEX['voiced']] > 0
    if 'voiced_mask' in batch:
        known = known & batch['voiced_mask']
    if 'state_mask' in batch:
        known = known & batch['state_mask'][..., STATE_INDEX['voiced']]

    def transition(values, valid):
        return (values[:, 1:] != values[:, :-1]) & valid[:, 1:] & valid[:, :-1]

    phones = batch['mel2ph']
    phone_known = (phones > 0) & batch.get('phone_mask', visible)
    pairs = visible[:, 1:] & visible[:, :-1]
    edge = transition(phones, phone_known) | transition(batch['voiced'], known)
    return pairs, pairs & edge, known


def frame_energy(coarse, target, batch, visible, config):
    """在实际对数幅度单位监督整帧谱能与有方向的变化，不对音频做增益修饰。

    单频点回归和八点一组的对数均值都可能忽略少数主峰。将每个 Mel 频带
    还原为功率后相加，再比较对数幅度。公共均值在差中抵消，不展开波形。
    """
    m = config.model
    x = torch.where(visible[..., None], coarse, 0.).float() * m.mel_std
    y = torch.where(visible[..., None], target.detach(), 0.).float() * m.mel_std
    error = .5 * (torch.logsumexp(x * 2., dim=-1) - torch.logsumexp(y * 2., dim=-1))
    pairs, edge, measured = _boundaries(batch, visible)
    uv = batch['voiced']
    # 约 60 ms 的字头窗口，遇到音频孔洞或只读上下文时停止扩展。
    near = F.pad(edge, (1, 0))
    for _ in range(2):
        near = near | F.pad(near[:, 1:] & pairs, (0, 1)) | F.pad(near[:, :-1] & pairs, (1, 0))
    heard = y.amax(-1) + m.mel_mean > -8.
    weight = visible.float() * (1. + (near & measured & ~uv & heard).float())

    def penalty(d):
        return F.smooth_l1_loss(d, torch.zeros_like(d), beta=.25, reduction='none')
    level = weighted_mean(penalty(error), weight)
    change = weighted_mean(penalty(error.diff(dim=1)), pairs.float() + edge.float())
    return level + .5 * change


def batch_structure(coarse, target, flow, batch, visible, mel_std):
    """复用同一次流匹配监督整批。输入均为归一化 Mel，差值还原到对数 Mel 单位。

    每八个频点一组，对数幅度取均值。先降维再作差，整批额外保留的是 16 带
    特征，不展开第二条 128 维生成路径。细粒度窄峰仍由原逐点及八步目标监督。
    """
    def bands(x):
        safe = torch.where(visible[..., None], x, 0.)
        return safe.unflatten(-1, (-1, 8)).mean(-1, dtype=torch.float32)

    # 直线路径的当前点 + (1-t) * 预测速度与目标的差，正好是剩余时间乘速度误差。
    # 线性分组可提前，不向参考速度或抽样时间反传。这不是八步 Heun 的结果。
    coarse_error = (bands(coarse) - bands(target.detach())) * mel_std
    velocity_error = bands(flow['predicted_velocity']) - bands(flow['expected_velocity'].detach())
    remaining = 1. - flow['time'].detach().float()[:, None, None]
    flow_error = velocity_error * (remaining * mel_std)

    # 时间差分只用连续可监督的两帧。音素切换和清浊切换取并集，同一处最多计两倍。
    # 缺失标签只取消相应的额外权重，不把只读前文、音频孔洞或 padding 当成静音。
    pairs, boundary, _ = _boundaries(batch, visible)
    pair_weight = pairs.float() + boundary.float()

    def penalty(error, weight):
        # 保留差分符号再做平滑 L1：反向的起伏不能因绝对变化量相同而得零分。
        loss = F.smooth_l1_loss(error, torch.zeros_like(error), beta=.25, reduction='none')
        return weighted_mean(loss, weight)

    def structure(error):
        level = penalty(error, visible)
        contrast = penalty(error.diff(dim=-1), visible)
        motion = penalty(error.diff(dim=1), pair_weight)
        return (level + contrast + motion) / 3.

    return structure(coarse_error), structure(flow_error)


def paired_texture(mel, target, mask, *, clear=None, endpoint=False):
    """只用同句真实频带变化约束细节，输入为未标准化的对数 Mel。

    逐点拟合常把同一音素内的不同唱法平均掉。这里同时约束方向、局部起伏、
    整句变化幅度和邻频对比。参考量全部来自有效录音，不在推理时增强或加噪。
    """
    if mel.shape != target.shape or mel.ndim != 3 or mel.shape[:2] != mask.shape:
        raise ValueError('纹理监督要求同形 [B,T,M] Mel 及 [B,T] 有效域')
    if mask.dtype != torch.bool or mel.shape[-1] % 8 or mel.shape[-1] < 8:
        raise ValueError('纹理监督需要布尔遮罩以及能按八个频点分组的 Mel')
    x = torch.where(mask[..., None], mel.float(), 0.)
    y = torch.where(mask[..., None], target.detach().float(), 0.)
    heard = mask & (y.amax(-1) > -8.)
    pair = heard[:, 1:] & heard[:, :-1]

    def robust(delta, valid):
        cost = F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=.2, reduction='none')
        return weighted_mean(cost, valid)

    def bands(z):
        # 在功率域合并再取对数；防止把低能谷底和真实主峰按相同贡献平均。
        return .5 * torch.logsumexp(2. * z.unflatten(-1, (-1, 8)), dim=-1)

    def rms(z):
        # 保证平坦区也能反传有限梯度；方向项负责给完全平坦的预测指出变化方向。
        return (z.square().mean(-1) + .0004).sqrt()

    def contrast(z):
        # 最后一组只含七条相邻边；以 0 补齐，不在高频边界虚构额外谱峰。
        return rms(F.pad(z.diff(dim=-1), (0, 1)).unflatten(-1, (-1, 8)))
    gx, gy = bands(x), bands(y)
    dx, dy = gx.diff(dim=1), gy.diff(dim=1)
    direction = robust(dx - dy, pair)
    peaks = robust(contrast(x) - contrast(y), heard)
    # 七个相邻帧对约 81 ms。整窗有录音才计入，短句仍有逐对方向监督。
    if dx.shape[1] >= 7:
        region = pair.unfold(1, 7, 7).all(-1)
        motion = robust(rms(dx.unfold(1, 7, 7)) - rms(dy.unfold(1, 7, 7)), region)
    else:
        motion = direction.new_zeros(())

    if endpoint:
        # 八步终点已独立做逐点和边缘监督，重点补短窗动态。
        result = .10 * direction + 1.25 * motion + .20 * peaks
    else:
        # 每句独立求每带的起伏，长句、响句不能替另一句补偿。绝不跨缺口求差。
        strength = torch.where(pair[..., None], dx.abs() - dy.abs(), 0.).sum(1)
        strength = strength / pair.sum(1, keepdim=True).clamp_min(1)
        # 当强度刚好相同但方向反了，绝对值尖点会抵消纠正方向的第一步。
        # 在很小的强度误差附近改为二次过渡，允许方向项先将反相斜率拉回。
        symmetric = F.smooth_l1_loss(strength, torch.zeros_like(strength), beta=.02, reduction='none')
        average = weighted_mean(symmetric, pair.any(1))
        result = .16 * direction + .40 * motion + .20 * peaks + .55 * average
    if clear is not None:
        if clear.shape != mask.shape or clear.dtype != torch.bool:
            raise ValueError('清音监督需要同形 bool[B,T] 可信清音遮罩')
        result = result + .18 * robust(gx - gy, heard & clear)
    return result


def add_structure(terms, coarse, target, flow, batch, visible, config, step):
    """辅助项共用原分支权重，流匹配未启用时不提前训练速度头。"""
    loss = config.loss
    warmup = ramp(step, loss.flow_start_step, loss.flow_warmup_steps)
    envelope, velocity = batch_structure(coarse, target, flow, batch, visible, config.model.mel_std)
    energy = frame_energy(coarse, target, batch, visible, config)
    m = config.model
    _, _, measured = _boundaries(batch, visible)
    texture = paired_texture(coarse.float() * m.mel_std + m.mel_mean,
                             target.detach().float() * m.mel_std + m.mel_mean, visible,
                             clear=measured & ~batch['voiced'])
    terms['coarse_texture'] = texture
    terms['coarse_energy'] = energy
    terms['coarse_structure'] = envelope
    terms['flow_path_structure'] = velocity
    # 主目标仍决定逐点拟合和真实八步采样。单步近似只作小比例的辅助约束。
    terms['total'] = terms['total'] + (loss.mel * (.1 * envelope + .05 * energy + .25 * texture)
                                     + .1 * loss.flow * warmup * velocity)


def endpoint_detail(mel, target, mask):
    """约束八步终点的字头变化和谱峰边缘；用同句有方向的差分，避免奖励白噪声。

    不跨句、不跨音频孔洞。忽略真实 Mel 在截底附近的量化变化；
    遇到平坦预测，带符号的目标仍能给出正确方向的梯度。
    """
    x = torch.where(mask[..., None], mel.float(), 0.)
    y = torch.where(mask[..., None], target.detach().float(), 0.)

    def edge(a, b, ref_a, ref_b, valid):
        delta = ref_b - ref_a
        # 高于截底约 6 dB、梯度不为零的真实边缘获额外权重，限制极端响度影响。
        audible = torch.maximum(ref_a, ref_b) > -10.8
        weight = valid[..., None] & audible
        penalty = F.smooth_l1_loss(b - a, delta, reduction='none', beta=.25)
        return weighted_mean(penalty * (1. + delta.abs().clamp_max(1.)), weight)

    time = edge(x[:, :-1], x[:, 1:], y[:, :-1], y[:, 1:], mask[:, :-1] & mask[:, 1:])
    freq = edge(x[..., :-1], x[..., 1:], y[..., :-1], y[..., 1:], mask)
    return (time + freq) * .5
