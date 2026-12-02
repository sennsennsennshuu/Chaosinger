"""从分析图的构音描述符提取低权重的相对方向证据。"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from basics.controls import CONTROL_NAMES
from basics.masking import supervision_mask
from preprocessing.periodicity import ARTICULATORY_GROUPS


_OPENNESS = CONTROL_NAMES.index('vowel_openness')
_NASALITY = CONTROL_NAMES.index('nasality')
_BRIGHTNESS = CONTROL_NAMES.index('resonance_brightness')
# MRI 开度是归一化几何描述符。EMA 的垂直轴向上为正，槽位依次 TT/TB/TD/UL/LL/LI。
_EMA = ARTICULATORY_GROUPS['ema'][0]
_UPPER_LIP_Y, _LOWER_LIP_Y, _LOWER_INCISOR_Y = (_EMA + 3 * slot + 1 for slot in (3, 4, 5))
# 舌超声的 x 是固定的采样网格，只用轮廓 y 检验配对时的舌形稳定性。
_TONGUE_SPAN = slice(*ARTICULATORY_GROUPS['ultrasound'])
_TONGUE_Y = slice(ARTICULATORY_GROUPS['ultrasound'][0] + 1, ARTICULATORY_GROUPS['ultrasound'][1], 2)
_LIP_JAW_Y = slice(_UPPER_LIP_Y, _LOWER_INCISOR_Y + 1, 3)


def articulation_direction(state, batch, *, seconds_per_frame: float):
    """同一元音、同一音符、近 F0 的帧对提供序关系，质量仅作权重。"""
    lag = max(1, round(.08 / seconds_per_frame))
    values = batch['analysis_articulation'].float()
    # where 直接选择质量或零，省去对完整质量数组取反、克隆再填零的额外遍历。
    # 这里只缩小本目标实际读取的通道范围，B/T 两个维度和所有配对均完整保留。
    quality = batch['analysis_articulation_quality']
    valid = batch['analysis_articulation_valid']
    tongue_quality = torch.where(valid[..., _TONGUE_SPAN], quality[..., _TONGUE_SPAN].float(), 0.)
    oral_quality = torch.where(valid[..., :12], quality[..., :12].float(), 0.)
    ema_quality = torch.where(valid[..., _LIP_JAW_Y], quality[..., _LIP_JAW_Y].float(), 0.)
    left, right = slice(None, -lag), slice(lag, None)
    # 原目标只读取前 12 个 MRI 槽、32 个舌轮廓 y 和 3 个 EMA y。
    # 分别做差后仍按原顺序计算唇/颌差，避免无用的完整 106 通道差分。
    delta = values[:, right, :12] - values[:, left, :12]
    ema_delta = values[:, right, _LIP_JAW_Y] - values[:, left, _LIP_JAW_Y]
    pair_quality = torch.minimum(oral_quality[:, right], oral_quality[:, left])
    ema_quality = torch.minimum(ema_quality[:, right], ema_quality[:, left])
    # 保留超声区的交错布局，再取 y 槽，使后续 32 项浮点归约沿用原步长 2。
    # 直接压紧为 32 连续通道会改变归约末位，并已在候选实测中被淘汰。
    tongue_quality = torch.minimum(tongue_quality[:, right], tongue_quality[:, left])[..., 1::2]
    # 同一条录音内同一音素事件，不比较不同歌手、起音、清辅音或鼻尾。
    stable = (supervision_mask(batch) & ~batch['note_rest'] & batch['voiced']
              & batch['analysis_masks'][..., 4] & batch['analysis_stable_vowel']
              & (batch['phone_phase'] >= .15) & (batch['phone_phase'] <= .85))
    phone = batch['mel2ph']
    log_f0 = batch['f0'].float().clamp_min(1.).log2()
    midi = batch['note_midi']
    phase, length = batch['note_phase'], batch['note_duration']
    # MIDI 相同也可能是两个相邻重发音符。用相位差乘时长核对属于同一个事件。
    same_note = ((midi[:, right] == midi[:, left]) & (length[:, right] == length[:, left])
                 & (((phase[:, right] - phase[:, left]) * length[:, left] - lag * seconds_per_frame).abs()
                    < .1 * seconds_per_frame))
    paired = (stable[:, right] & stable[:, left] & (phone[:, right] == phone[:, left])
              & same_note & ((log_f0[:, right] - log_f0[:, left]).abs() < (50. / 1200.)))

    tongue_delta = values[:, right, _TONGUE_Y] - values[:, left, _TONGUE_Y]
    tongue_support = torch.count_nonzero(tongue_quality > 0., dim=-1) >= 16
    # 固定 32 个 y 槽，均值就是同次求和除以 32；复用分母，减少一次归约。
    # 32 为二的幂，FP32 缩放保持原均值的数值；不使用近似或降低精度。
    tongue_quality_sum = tongue_quality.sum(dim=-1)
    tongue_motion = (tongue_delta.square() * tongue_quality).sum(dim=-1) / tongue_quality_sum.clamp_min(1e-6)
    tongue_weight = (tongue_quality_sum / tongue_quality.shape[-1]) * (paired & tongue_support & (tongue_motion < .15 ** 2))

    # 三个互不重叠的控制轴共享时间差分，减少六条切片反向的零张量分配。
    # 仍先切两端再各自转 FP32，保留旧版半精度状态回传时的转换位置。
    movement = state[:, right].float() - state[:, left].float()

    def rank(axis, direction, weight):
        # 支持为零时返回可反传的零损失。分数只调节样本贡献，不能由学生降低以免除学习。
        return ((F.relu(.02 - direction * movement[..., axis]) * weight).sum() / weight.sum().clamp_min(1.),
                (weight > 0.).sum())

    # MRI 唇间和下颌给出候选方向，以 EMA 上下唇距离或相对下切牙位移交叉约束。
    lip_q = torch.minimum(ema_quality[..., 0], ema_quality[..., 1])
    jaw_q = torch.minimum(ema_quality[..., 0], ema_quality[..., 2])
    lip_delta = ema_delta[..., 0] - ema_delta[..., 1]
    jaw_delta = ema_delta[..., 0] - ema_delta[..., 2]
    channels = torch.stack((delta[..., 0] / .008, delta[..., 2] / .006, lip_delta / .4, jaw_delta / .4), -1)
    evidence = torch.stack((pair_quality[..., 0], pair_quality[..., 2], lip_q, jaw_q), -1)
    evidence = evidence * (channels.abs() >= 1.)
    positive = (evidence > 0.) & (channels > 0.)
    negative = (evidence > 0.) & (channels < 0.)
    opens = positive[..., :2].any(-1) & positive[..., 2:].any(-1) & ~negative.any(-1)
    closes = negative[..., :2].any(-1) & negative[..., 2:].any(-1) & ~positive.any(-1)
    opening_weight = torch.minimum(evidence[..., :2].amax(-1), evidence[..., 2:].amax(-1))
    openness, open_pairs = rank(_OPENNESS, opens.float() - closes.float(),
                                tongue_weight * opening_weight * (opens | closes))

    # 腭咽区的开口代理用于相对鼻化。要求稳定的舌形及唇/颌条件，排除改变元音造成的鼻化混淆。
    velum = delta[..., 9]
    oral_stable = (opening_weight == 0.) & (evidence[..., :2].sum(-1) == 0.) & (evidence[..., 2:].sum(-1) == 0.)
    oral_support = torch.minimum(pair_quality[..., 0], torch.maximum(lip_q, jaw_q))
    nose, nose_pairs = rank(_NASALITY, velum.sign(), tongue_weight * oral_support * pair_quality[..., 9]
                            * (oral_stable & (velum.abs() >= .01)))

    # 咽腔变化只增加声道确有变动的证据。明暗的方向来自原两段谐波能量比，
    # 单独的咽腔宽度没有跨元音通用的明暗或 Twang 极性。
    measured = batch['analysis_acoustic'].float()
    # 明暗只用原声学通道 1、2，不对其余七个质量通道创建中间结果。
    spectral_q = torch.where(batch['analysis_acoustic_valid'][..., 1:3],
                             batch['analysis_acoustic_quality'][..., 1:3].float(), 0.)
    contrast = measured[..., 2] - measured[..., 1]
    contrast_change = contrast[:, right] - contrast[:, left]
    band_q = torch.minimum(spectral_q[..., 0], spectral_q[..., 1])
    band_q = torch.minimum(band_q[:, right], band_q[:, left])
    pharynx_q = (pair_quality[..., 10:12] * (delta[..., 10:12].abs() >= .01)).amax(-1)
    brightness, brightness_pairs = rank(_BRIGHTNESS, contrast_change.sign(), tongue_weight * pharynx_q * band_q
                                        * (contrast_change.abs() >= 2.))
    return (openness + .25 * (nose + brightness)) / 1.5, {
        'articulation_openness': openness, 'articulation_openness_pairs': open_pairs,
        'articulation_nasality': nose, 'articulation_nasality_pairs': nose_pairs,
        'articulation_brightness': brightness, 'articulation_brightness_pairs': brightness_pairs,
    }
