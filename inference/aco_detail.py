"""可选的配乐谱合成分支：不读录音、时长标签或验证集统计，不改变已有模型权重。"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from basics.contract import STATE_INDEX, STATE_FIELDS


def score_pitch(values, batch, edits=None):
    """轻量收束偏离谱面的基线与滑音，保留颤音 FM 和用户手绘音高。

    三个音分分量严格按原模型合成，绝不只改送给声码器的 F0。
    对长滑音最多收回 31.5 音分，休止/清音和显式编辑直接保留。
    """
    code = values['condition_state']
    active = batch['frame_mask'] & values['voiced'] & ~batch['note_rest']
    if edits is not None:
        active = active & ~(edits['state_mask'][..., :5] > 0).any(-1)
    base, edge = values['base_cents'], values['transition_cents']
    offset = base + edge
    ratio = .35 * (90. / offset.abs().clamp_min(90.))
    ratio = torch.where(active, ratio, 0.)
    new_base, new_edge = base * (1. - ratio), edge * (1. - ratio)
    cents = new_base + new_edge + values['vibrato_cents']
    hz = (440. * torch.exp2((batch['note_midi'].double() - 69.) / 12. + cents.double() / 1200.)).float()
    valid = active & (hz >= 40.) & (hz <= STATE_FIELDS[STATE_INDEX['f0']].upper)
    adjusted = dict(values)
    state = code.clone()
    for name, updated in (('f0', hz), ('base_cents', new_base), ('transition_cents', new_edge)):
        idx = STATE_INDEX[name]
        spec = STATE_FIELDS[idx]
        adjusted[name] = torch.where(valid, updated, values[name])
        encoded = 2. * (updated - spec.lower) / (spec.upper - spec.lower) - 1.
        state[..., idx] = torch.where(valid, encoded, code[..., idx])
    adjusted['condition_state'] = state
    if 'state' in values:
        adjusted['state'] = state
    for name, x in (('pitch_cents', cents), ('f0_continuous', hz)):
        if name in values:
            adjusted[name] = torch.where(valid, x, values[name])
    return adjusted


def articulate(mel, voiced, mask):
    """在八步终点突出已有的谱峰、起音和收尾；孔洞和清浊交界不跨帧取样。

    只增强已经存在的局部变化，静音截底处不抬噪。逐帧补偿能量差，
    避免靠整体增益制造更清楚的错觉。未增加新的随机数。
    """
    x = torch.where(mask[..., None], mel.float(), 0.)
    def neighbor(left, right):
        pair = mask[:, left] & mask[:, right] & (voiced[:, left] == voiced[:, right])
        return torch.where(pair[..., None], x[:, left] - x[:, right], 0.)
    backward = neighbor(slice(1, None), slice(None, -1))
    slope = (F.pad(backward, (0, 0, 1, 0)) - F.pad(backward, (0, 0, 0, 1))) * .5
    smooth = F.avg_pool1d(x, 5, stride=1, padding=2, count_include_pad=False)
    # 44.1 kHz、128 bin 声码器的中高频带：谐波结构已经鲜明时不再锐化。
    # 用局部谱差而不是歌手、性别或绝对音高作门控，减少高音金属感。
    if x.shape[-1] != 128:
        raise ValueError('声学细节模式需要 128 维 Mel')
    contrast = x[..., 65:98].diff(dim=-1).abs().mean(dim=-1, keepdim=True)
    strength = torch.where(voiced[..., None], .38 * ((.61 - contrast) / .30).clamp(0., 1.), .14)
    delta = (.24 * slope.tanh() + strength * (x - smooth).tanh()) * ((x + 11.4) / 2.).clamp(0., 1.)
    peak = x.amax(-1, keepdim=True)
    # 以相同峰值平移后再换算线性能量，避免极端声压下指数溢出。
    ratio = ((2 * (x - peak + delta)).exp().sum(-1, keepdim=True)
             / (2 * (x - peak)).exp().sum(-1, keepdim=True))
    corrected = x + delta - .5 * ratio.log()
    return torch.where(mask[..., None], corrected.clamp_min(-11.512925), mel).to(mel.dtype)
