"""预测谱的句尾动态控制。只在已转弱的元音上跟随声压，不改声带振动或谱面时钟。"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from basics.contract import STATE_INDEX, STATE_SLICES


def release_mel(mel, voiced, mask, state, edits=None):
    """识别很快进入持续停顿、且两个模型都预测在收声的有声段。

    由先前的响度和当前谱能共同决定力度；没有变化的持续音不处理。
    44.1 kHz / 512 hop。所有窗口都按帧计算，独立于音符长度和颤音。
    """
    if mel.shape[-1] != 128:
        raise ValueError('句尾动态控制需要 128 维 Mel')
    valid = voiced & mask
    x = torch.where(mask[..., None], mel.float(), 0.)
    level = .5 * torch.logsumexp(2. * x, dim=-1)
    rms = state[..., STATE_INDEX['dyn_log_rms']].float() * 8. - 6.

    def avg(values, radius):
        return F.avg_pool1d(values[:, None], 2 * radius + 1, 1, radius,
                            count_include_pad=False)[:, 0]

    # 用连续 14 帧停顿确定句间空隙，忽略单字的清辅音。只看前方半秒。
    pause = -F.max_pool1d(-F.pad((~valid).float()[:, None], (0, 61), value=1.), 14, 1)
    near = F.max_pool1d(pause, 49, 1)[:, 0]
    # 先求 80 ms 有声均值，避免把单帧尖峰误作力度峰。不足窗口长度时仅统计句内帧。
    counts = avg(valid.float(), 3).clamp_min(.1)
    def recent_peak(value):
        y = avg(torch.where(valid, value, 0.), 3) / counts
        y = torch.where(valid, y, -100.)
        return y, F.max_pool1d(F.pad(y[:, None], (54, 0), value=-100.), 55, 1)[:, 0]
    env, peak = recent_peak(level)
    dyn, loud = recent_peak(rms)
    # 很轻的弱起不重复压低。只在主音后两侧预测都转弱时衰减，切勿扩大边缘噪声。
    decrease = torch.minimum(peak - env, loud - dyn)
    strength = ((decrease - .22) / .86).clamp(0., 1.) * ((loud + 3.6) / .95).clamp(0., 1.)
    depth = avg(torch.where(valid, strength * near, 0.), 5)
    depth = depth * ((dyn + 5.) / 1.3).clamp(0., 1.)
    # 禁止跨越前文/音频空洞取参考。句尾的连续 padding 等价于自然句末；
    # 内部孔洞两侧覆盖到任一统计窗口的帧保持原谱，避免借用另一段力度。
    before = mask.long().cumsum(1) > 0
    after = mask.flip(1).long().cumsum(1).flip(1) > 0
    gap = ~mask & before & after
    touches_gap = F.max_pool1d(gap.float()[:, None], 135, 1, 67)[:, 0] > 0
    valid = valid & ~touches_gap
    if edits is not None:
        # 用户手绘力度和高频分量优先。保留音色控制，不写回用户曲线。
        reserved = torch.zeros_like(mask)
        for group in ('dynamics', 'hf_harmonic', 'hf_aperiodic'):
            reserved |= (edits['state_mask'][..., STATE_SLICES[group]] > 0).any(-1)
        valid = valid & ~reserved
    # 句末中高频比基频先收；低于对数谱截底的区域保持原值。
    tilt = ((torch.arange(128, device=x.device) - 22.) / 48.).clamp(0., 1.)
    proposal = x - depth[..., None] * (.38 + .4 * tilt)
    return torch.where(valid[..., None], torch.maximum(proposal, x.clamp_max(math.log(1e-5))), mel).to(mel.dtype)
