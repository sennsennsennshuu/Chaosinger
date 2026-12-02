"""版本化音符局部颤音时钟；推理只读取乐谱、模型预测和用户控制。

整句唯一相位不能独立解释各次起音的颤音初相。本模块保持原有phase投影的
参数和形状，用每个真实音符内的池化值确定初相；不读取录音、F0伪标签或
训练后验。周期幅度同时在音符边界重取，防止零速率把整句锚在首帧。
"""
from __future__ import annotations

import math

import torch


def note_phase_clock(rate_hz, phase_logits, batch, *, seconds_per_frame, wrapped=False):
    """返回[B,T]相位和音符起点；可选返回周期内相位及独立FP64周期索引。

    按原note_phase*note_duration还原源音符起点，区分重复同音高事件。
    每个音符只池化一个初相，不能用逐帧任意相位吞掉速率语义。频率采用
    梯形积分；可见片段若从音符中间开始，首帧保留原谱内已过时长，未将
    裁切开头偷偷当作真实音符起点。缺失历史的速率以首个可见预测外推。
    默认仍返回原二元组并保留原运算顺序；wrapped=True时返回三元组，
    先在FP64的圈数坐标内拆分整数周期，最后才将[0,2π)内相位转float。
    这样长音符不再把数百弧度先舍入到float32后送sin；floor不切断圈内
    相位对rate/初相的梯度，独立cycles继续供幅度锚点判断跨周期事件。
    """
    mask = batch['frame_mask']
    duration = batch['note_duration'].float()
    score_phase = batch['note_phase'].float()
    positions = torch.arange(rate_hz.shape[1], device=rate_hz.device)[None].expand_as(mask)
    source_start = positions.float() * seconds_per_frame - score_phase * duration
    valid = mask & (duration > 0.)
    tolerance = max(1e-5, seconds_per_frame * 1e-3)
    same = (valid[:, 1:] & valid[:, :-1]
            & ((source_start[:, 1:] - source_start[:, :-1]).abs() <= tolerance)
            & ((duration[:, 1:] - duration[:, :-1]).abs() <= tolerance)
            & (batch['note_midi'][:, 1:] == batch['note_midi'][:, :-1])
            & (batch['note_rest'][:, 1:] == batch['note_rest'][:, :-1]))
    starts = valid & torch.cat((torch.ones_like(valid[:, :1]), ~same), dim=1)
    groups = starts.long().cumsum(1)
    # 第0组用于无效帧；真实事件最多T个，额外一列避免末事件索引越界。
    summed = phase_logits.new_zeros((rate_hz.shape[0], rate_hz.shape[1] + 1), dtype=torch.float32)
    summed = summed.scatter_add(1, groups, phase_logits.float() * valid)
    counts = torch.zeros_like(summed).scatter_add(1, groups, valid.float())
    offset = (math.pi * (summed / counts.clamp_min(1.)).tanh()).gather(1, groups)
    anchors = torch.cummax(torch.where(starts, positions, torch.zeros_like(positions)), dim=1).values
    rate = rate_hz.double()
    increments = torch.cat((torch.zeros_like(rate[:, :1]),
                            .5 * (rate[:, 1:] + rate[:, :-1]) * seconds_per_frame), dim=1)
    increments = torch.where(starts, 0., increments)
    accumulated = increments.cumsum(1)
    elapsed = (score_phase * duration).double().gather(1, anchors)
    local = accumulated - accumulated.gather(1, anchors) + rate.gather(1, anchors) * elapsed
    if wrapped:
        turns = local + offset.double() / (2. * math.pi)
        cycles = torch.floor(turns)
        phase_wrapped = ((turns - cycles) * (2. * math.pi)).float()
        # 无效帧仍使用原零相位/零周期语义；有效片段恢复时由starts重新锚定。
        return phase_wrapped * mask, starts, cycles * mask
    return ((2. * math.pi * local).float() + offset) * mask, starts


def note_cycle_envelope(extent, phase, starts, *, cycles=None):
    """每个周期或新音符重取幅度，不以rate=0关闭整个音符的学习。

    周期内仍只采用一个慢包络值，避免利用逐帧幅度曲线另造载波频率。
    手动rate=0保持合法：每个新音符仍有自己的幅度锚点，未误取整句首帧。
    wrapped相位必须配套传入独立FP64周期索引，不能由圈内相位重新floor，
    否则所有周期都会被误认为第0圈。未提供cycles时保留原默认接口行为。
    """
    if cycles is None:
        cycles = torch.floor(phase.float() / (2. * math.pi)).long()
    changes = torch.cat((torch.ones_like(starts[:, :1]), cycles[:, 1:] != cycles[:, :-1]), dim=1)
    boundaries = starts | changes
    positions = torch.arange(phase.shape[1], device=phase.device)[None].expand_as(cycles)
    anchors = torch.cummax(torch.where(boundaries, positions, torch.zeros_like(positions)), dim=1).values
    return extent.gather(1, anchors.unsqueeze(-1))
