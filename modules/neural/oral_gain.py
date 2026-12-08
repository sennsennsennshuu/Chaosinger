"""D 节固定构音的录音增益干预；不增加模型参数或推理接口。

这是对同一录音施加标量增益的局部反事实，不是“更强的生理发声保持音色
不变”的假设。原始样本上的力度、谱形和口腔相关性仍由原目标学习。只对
有声且口腔/RMS 均有真实支持的帧计权；未知轴保持原值和原零权重。
"""
from __future__ import annotations

import math
import torch
from torch.utils.checkpoint import checkpoint

from basics.contract import (HF_APERIODIC_NAMES, HF_HARMONIC_NAMES,
                             STATE_FIELDS, STATE_INDEX)

DB_TO_LOG_AMPLITUDE = math.log(10.) / 20.
MEL_LOG_FLOOR = math.log(1.e-5)


def controlled_gain_intervention(state, batch, voiced, *, max_db, gain_db=None):
    """返回不裁剪、不改构音的 [B,T,32] 条件及逐句实际增益。

    dyn_log_rms 使用自然对数幅度；HF 的绝对 dB 通道随增益等量平移，
    频带比 dyn_sf_ring、时间导数、F0 和口腔四轴均保持原值。每句增益
    受所有有效绝对量的范围共同约束，避免 clamp 饱和制造不一致标签。
    gain_db 是可审计测试入口，生产使用 Torch 全局 RNG，随断点恢复。
    """
    mask, quality = batch['frame_mask'], batch['state_weight']
    if state.ndim != 3 or state.shape != quality.shape or state.shape[:2] != mask.shape:
        raise ValueError('D 增益干预要求同形 [B,T,32] 状态与逐轴权重')
    if (mask.dtype != torch.bool or voiced.dtype != torch.bool or voiced.shape != mask.shape
            or not math.isfinite(max_db) or not 0 < max_db <= 6.):
        raise ValueError('D 增益干预要求 bool 时轴/清浊及 (0,6] dB 轻量范围')
    if not torch.isfinite(quality).all() or (quality < 0).any():
        raise ValueError('D 增益干预不接受非有限或负监督权重')
    audio = mask & batch.get('loss_frame_mask', mask) & batch.get('audio_frame_mask', mask)
    jaw, rms = STATE_INDEX['jaw_lip_aperture'], STATE_INDEX['dyn_log_rms']
    supported = audio & voiced & (quality[..., jaw] > 0) & (quality[..., rms] > 0)
    # RMS 接近测量下限时，纯增益不再满足无截底的 log-Mel 平移假设。
    rms_field = STATE_FIELDS[rms]
    physical_rms = (state[..., rms].float() + 1.) * ((rms_field.upper - rms_field.lower) / 2.) + rms_field.lower
    supported &= physical_rms > -11. + max_db * DB_TO_LOG_AMPLITUDE
    scales = state.new_zeros(state.shape[-1], dtype=torch.float32)
    scales[rms] = 2. * DB_TO_LOG_AMPLITUDE / (rms_field.upper - rms_field.lower)
    for name in HF_HARMONIC_NAMES + HF_APERIODIC_NAMES:
        index = STATE_INDEX[name]
        field = STATE_FIELDS[index]
        scales[index] = 2. / (field.upper - field.lower)
    change = audio[..., None] & (quality > 0) & (scales > 0)
    if gain_db is None:
        requested = (2. * torch.rand(state.shape[0], device=state.device) - 1.) * max_db
    else:
        requested = torch.as_tensor(gain_db, device=state.device, dtype=torch.float32)
        if requested.shape != (state.shape[0],) or not torch.isfinite(requested).all() or (requested.abs() > max_db).any():
            raise ValueError('显式 D 增益必须为有限 [B]，且不超过 max_db')
    # 按实际增益方向检查余量：在下限的静音/弱频带仍可增益，在上限
    # 的通道仍可减益；对称余量会错误地让整句增强永久失活。
    room = (1. - requested.sign()[:, None, None] * state.detach().float()) / scales.clamp_min(1.e-12)
    room = torch.where(change, room.clamp_min(0.), torch.full_like(room, max_db))
    limit = room.amin(dim=(1, 2)).clamp(max=max_db)
    actual = requested.sign() * torch.minimum(requested.abs(), limit)
    actual = torch.where(supported.any(1), actual, torch.zeros_like(actual))
    supported &= actual[:, None].abs() > 1.e-6
    shifted = torch.where(change, state.float() + actual[:, None, None] * scales, state.float())
    # 质量随原真实几何/RMS 支持，不让新分支把低置信帧升级成真值。
    weight = torch.minimum(quality[..., jaw], quality[..., rms]) * supported
    return {'state': shifted, 'log_gain': actual[:, None, None] * DB_TO_LOG_AMPLITUDE,
            'gain_db': actual, 'weight': weight}


def gain_decoupled_forward(model, batch, f0, voiced, state, *, noise=None, steps=0):
    """ACO 训练专用成对前向；eval/无梯度/未启用时没有抽样或额外图。

    增益分支只返回 Mel；原始 Flow、微观声源和波形监督全部使用原前向。
    第二次声学前向用非重入检查点重算激活，并重放首次 Dropout/DropPath
    的随机掩码，使两次输出差异可归因于增益条件。局部 fork 恢复调用者
    RNG，正式断点仍能逐值恢复；不复制模型、不改变独立 FFN4 的结构。
    """
    training = getattr(model.config, 'training', None)
    loss = getattr(model.config, 'loss', None)
    probability = getattr(training, 'oral_gain_probability', 0.)
    eligible = (model.training and torch.is_grad_enabled() and not steps
                and not torch.onnx.is_in_onnx_export()
                and getattr(loss, 'oral_gain_decoupling', 0.) > 0 and probability > 0
                and 'state_weight' in batch and 'mel' in batch)
    plan = None
    if eligible and (probability >= 1. or bool(torch.rand((), device=state.device) < probability)):
        plan = controlled_gain_intervention(state, batch, voiced,
            max_db=training.oral_gain_max_db)
        if not bool((plan['weight'] > 0).any()):
            plan = None
    # 增量只抽样一次；两条干净条件分别加同一增量，不能在第二路再抽噪。
    # 抽样发生在 Dropout RNG 快照之前，重放 Dropout 不会重复消费 jitter。
    jitter = model._sample_state_jitter(state, batch['frame_mask'])
    # CPU 路径绝不为了记录 RNG 而初始化 CUDA。
    devices = [state.device.index if state.device.index is not None else torch.cuda.current_device()] if state.is_cuda else []
    cpu_rng = torch.get_rng_state() if plan is not None else None
    cuda_rng = torch.cuda.get_rng_state(state.device) if plan is not None and state.is_cuda else None
    output = model.render_external(batch, f0, voiced, state, noise=noise, steps=steps, state_jitter=jitter)
    if plan is None:
        return output
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(cpu_rng)
        if state.is_cuda:
            torch.cuda.set_rng_state(cuda_rng, state.device)
        augmented_mel = checkpoint(
            lambda code: model.render_external(batch, f0, voiced, code, state_jitter=jitter)['mel'],
            plan['state'], use_reentrant=False, preserve_rng_state=True)
    output['oral_gain'] = {**plan, 'mel': augmented_mel}
    return output
