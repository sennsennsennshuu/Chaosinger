"""原录音F0的可拒判颤音观测及训练辅助；不增加模型参数或人工声乐标签。

验收历史：旧全句排除口径32项为31通过/1失败，5Hz/s chirp实际16/25，失败回执保留。
当前合同：严格长窗回放原chirp=0断言；短窗验证局部估计，不冒充整句排除能力。
数值核心与固定gate未因此调整；新版合同测试及原失败记录见对应test文件。
冻结语义：supported只表示窗口内存在可拟合调制，不宣称整音符/整句速率平稳。
该chirp的局部速率误差<=0.161Hz，但整段扫频；两种口径必须分开报告。
历史：严格v1（1.28秒/1cent）曾23项CPU检查通过，该记录不代表本次v2通过。
用户回报120条valid：严格4颤音/0直音；短窗去元音过滤143颤音/67直音，非本文件重测结果。
同父训练与声乐/听感验收由主线执行。本文件不启动设备任务、不读写语料或检查点。

观测是局部、近似平稳的基频周期调制证据，不等同于歌手生理或完整声乐语义。
无支持不等于没有颤音；不足周期、噪声、滑音或分析器不可靠时均主动弃权。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from functools import lru_cache
import math

import torch
from torch.nn import functional as F

from basics.masking import supervision_mask


@dataclass(frozen=True)
class VibratoEvidenceConfig:
    """固定工程门槛，必须随实验保存；置信度/区间不是统计校准概率/置信区间。"""
    window_seconds: float = .64
    hop_seconds: float = .10
    search_min_hz: float = 1.5
    search_max_hz: float = 16.
    frequency_step_hz: float = .125
    min_cycles: float = 2.4
    boundary_seconds: float = .08
    minimum_extent_cents: float = 8.
    minimum_fit: float = .55
    minimum_peak_contrast: float = .10
    minimum_acoustic_fraction: float = .9
    maximum_jump_cents: float = 300.
    maximum_trend_range_cents: float = 200.
    maximum_half_phase_radians: float = 1.
    maximum_half_amplitude_ratio: float = 2.5
    maximum_rate_uncertainty_hz: float = 1.1
    straight_maximum_rms_cents: float = 6.
    straight_maximum_trend_range_cents: float = 45.

    @classmethod
    def strict_history(cls):
        """历史严格v1的原数值；保留以复放旧证据，不冒充新默认验收。

        旧observations还曾强制analysis_stable_vowel过滤；现在统一移除该
        分类过滤，因此完整旧覆盖只能看原回执，不能仅凭本配置称完全复现。
        """
        return cls(window_seconds=1.28, hop_seconds=.16, min_cycles=3.5,
            boundary_seconds=.15, minimum_fit=.8, minimum_peak_contrast=.15,
            maximum_half_phase_radians=.6, maximum_half_amplitude_ratio=2.,
            maximum_rate_uncertainty_hz=.65, straight_maximum_rms_cents=1.,
            straight_maximum_trend_range_cents=30.)

    def profile_id(self):
        """profile名连同完整config进入观测回执；自定义参数不能冒充固定配置。"""
        if self == type(self)():
            return 'coverage_v2_20261129'
        if self == type(self).strict_history():
            return 'strict_v1_20261129_parameters_only'
        return 'custom'

    def validate(self, dt):
        values = asdict(self)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value <= 0. for value in (*values.values(), dt)):
            raise ValueError('颤音观测配置及帧步必须为有限正实数')
        if (self.window_seconds <= self.hop_seconds or self.search_min_hz >= self.search_max_hz
                or self.search_max_hz >= .5 / dt or self.search_max_hz <= 12.
                or self.frequency_step_hz > .5 or self.minimum_extent_cents >= 200.
                or not 0. < self.minimum_fit < 1.
                or not 0. < self.minimum_peak_contrast < 1.
                or not 0. < self.minimum_acoustic_fraction <= 1.
                or self.maximum_half_amplitude_ratio < 1.):
            raise ValueError('颤音观测配置越界，需覆盖公开0..12Hz并留出带外拒判区')


@lru_cache(maxsize=16)
def _cpu_bank(frames, dt, minimum, maximum, step):
    """预计算固定钟上的加权最小二乘基；缓存仅在CPU，不持有GPU显存。

    二次多项式作为慢趋势，与每个候选正弦同时拟合。先把正弦对趋势基
    正交化，再用2x2 Gram矩阵求解，保留原正弦系数的单边幅度单位。
    左右半窗各自重新拟合趋势，用同一全窗时间原点比较相位与幅度。
    """
    time = (torch.arange(frames, dtype=torch.float64) - (frames - 1) / 2.) * dt
    x = time / max(dt, float(time.abs().max()))
    polynomial = torch.stack((torch.ones_like(x), x, x.square()), -1)
    frequencies = torch.arange(minimum, maximum + step / 2., step, dtype=torch.float64)
    angles = 2. * math.pi * frequencies[:, None] * time[None]
    sinusoid = torch.stack((angles.sin(), angles.cos()), -1)
    weight = torch.hann_window(frames, periodic=False, dtype=torch.float64)
    weight = weight / weight.sum()

    def bank(local_weight):
        local_weight = local_weight / local_weight.sum()
        regression = torch.linalg.solve(polynomial.T @ (local_weight[:, None] * polynomial),
                                         polynomial.T * local_weight[None])
        residual_basis = sinusoid - torch.einsum('wc,cv,fvk->fwk', polynomial, regression, sinusoid)
        gram = torch.einsum('fwc,w,fwk->fck', residual_basis, local_weight, residual_basis)
        dual = torch.linalg.solve(gram, residual_basis.transpose(1, 2) * local_weight[None, None])
        return regression, gram, dual

    regression, gram, dual = bank(weight)
    left = weight * (time <= 0.)
    right = weight * (time >= 0.)
    _, _, left_dual = bank(left)
    _, _, right_dual = bank(right)
    return tuple(value.float() for value in (frequencies, polynomial, weight,
                                             regression, gram, dual, left_dual, right_dual))


def _check_inputs(f0, voiced, mask, note_phase, note_duration, optional):
    if f0.ndim != 2 or min(f0.shape) < 1 or not f0.is_floating_point():
        raise ValueError('原F0必须为非空浮点[B,T] Hz')
    for name, value in (('voiced', voiced), ('mask', mask), ('note_phase', note_phase),
                        ('note_duration', note_duration), *optional.items()):
        if value is not None and (value.shape != f0.shape or value.device != f0.device):
            raise ValueError(name + ' 必须与原F0同形同设备')
    for name, value in (('voiced', voiced), ('mask', mask), ('note_rest', optional['note_rest']),
                        ('acoustic_mask', optional['acoustic_mask']), ('sustain_mask', optional['sustain_mask'])):
        if value is not None and value.dtype != torch.bool:
            raise ValueError(name + ' 必须为布尔张量')
    if not note_phase.is_floating_point() or not note_duration.is_floating_point():
        raise ValueError('音符相位与秒数时长必须为浮点张量')
    if optional['mel2ph'] is not None and optional['mel2ph'].dtype != torch.long:
        raise ValueError('mel2ph 必须为int64的1基token位置，不能使用phone词表ID')


@torch.no_grad()
def extract_vibrato_evidence(f0, voiced, mask, note_phase, note_duration, *,
        seconds_per_frame, note_rest=None, note_midi=None, mel2ph=None,
        acoustic_mask=None, sustain_mask=None, config=None):
    """原录音的独立频率/单边幅度证据，返回窗口[B,K]及可审计拒判计数。

    mask应由调用方传入原supervision_mask；建议acoustic_mask使用已有
    analysis_masks[...,4]（独立声学周期共识），不能用网络预测清浊替代。
    可选sustain_mask仅用于调用方额外有效性约束，不要求单元音类别。缺少声学、休止或token边界
    证据时返回无支持，不把缺失当作全真。所有观测和质量在no_grad中计算。
    窗口禁止内部清浊/掩码缺口、同高重发和换token。带外最优频率也拒判。
    supported是固定profile下的窗口局部证据，不是整句/整音符平稳分类。
    短窗可能拟合速率连续变化的调制；不能据此把整段chirp称为恒速颤音。
    本入口不计算跨窗全局平稳gate；该语义通过evidence_scope显式记录。
    """
    cfg = config or VibratoEvidenceConfig()
    if not isinstance(cfg, VibratoEvidenceConfig):
        raise ValueError('config必须为VibratoEvidenceConfig')
    cfg.validate(seconds_per_frame)
    _check_inputs(f0, voiced, mask, note_phase, note_duration,
        dict(note_rest=note_rest, note_midi=note_midi, mel2ph=mel2ph,
             acoustic_mask=acoustic_mask, sustain_mask=sustain_mask))
    # 训练调用可位于AMP内；观测必须FP32，不能被外部autocast降成BF16。
    with torch.autocast(device_type=f0.device.type, enabled=False):
        return _extract(f0.detach().float(), voiced.detach(), mask.detach(),
            note_phase.detach().float(), note_duration.detach().float(),
            seconds_per_frame, cfg, note_rest, note_midi, mel2ph, acoustic_mask, sustain_mask)


def _extract(f0, voiced, mask, phase, duration, dt, cfg, rest, midi, phone, acoustic, sustain):
    batch, frames = f0.shape
    window = max(17, round(cfg.window_seconds / dt))
    window += 1 - window % 2
    hop = max(1, round(cfg.hop_seconds / dt))
    shape = (batch, max(0, (frames - window) // hop + 1))
    # 同一种输出结构处理短乐句，辅助能返回连接预测图的零且不制造负例。
    if shape[1] == 0:
        empty = f0.new_zeros(shape)
        return {'schema': 'chaosinger.vibrato_evidence.v1', 'profile_id': cfg.profile_id(),
            'evidence_scope': 'window_local', 'global_stationarity': 'not_evaluated', 'rate_hz': empty,
            'extent_cents': empty.clone(), 'supported': empty.bool(), 'confidence': empty.clone(),
            'rate_uncertainty_hz': empty.clone(), 'extent_uncertainty_cents': empty.clone(),
            'window_frames': window, 'hop_frames': hop, 'input_frames': frames,
            'config': asdict(cfg), 'straight_supported': empty.bool(),
            'window_smooth_cents': empty[..., None].expand(*shape, window),
            'window_residual_cents': empty[..., None].expand(*shape, window),
            'counts': {'vibrato_windows': f0.new_tensor(0, dtype=torch.long),
                'vibrato_supported_windows': f0.new_tensor(0, dtype=torch.long),
                'vibrato_short_sequences': f0.new_tensor(batch, dtype=torch.long),
                'vibrato_rejected_windows': f0.new_tensor(0, dtype=torch.long),
                'vibrato_straight_windows': f0.new_tensor(0, dtype=torch.long)}, 'diagnostics': {}}
    zeros = torch.zeros_like(mask)
    rest = torch.ones_like(mask) if rest is None else rest.detach()
    acoustic = zeros if acoustic is None else acoustic.detach()
    phone = torch.zeros_like(mask, dtype=torch.long) if phone is None else phone.detach()
    sustain = torch.ones_like(mask) if sustain is None else sustain.detach().bool()
    finite = torch.isfinite(f0) & (f0 > 0.) & torch.isfinite(phase) & torch.isfinite(duration)
    valid = mask & voiced & ~rest & finite & (duration > 0.) & (phase >= 0.) & (phase <= 1.) & sustain
    cents = torch.where(finite, 1200. * torch.log2(f0.clamp_min(1e-8) / 440.), 0.)
    times = torch.arange(frames, device=f0.device).float()[None] * dt
    onset = times - phase * duration
    edge = torch.minimum(phase, 1. - phase) * duration
    tolerance = max(1e-5, dt * 1e-3)
    unfold = lambda value: value.unfold(1, window, hop)
    source = unfold(cents)
    all_valid = unfold(valid).all(-1)
    same_note = ((unfold(onset).amax(-1) - unfold(onset).amin(-1) <= tolerance)
                 & (unfold(duration).amax(-1) - unfold(duration).amin(-1) <= tolerance))
    if midi is not None:
        same_note &= unfold(midi.detach()).amax(-1) == unfold(midi.detach()).amin(-1)
    same_phone = (unfold(phone).amin(-1) > 0) & (unfold(phone).amin(-1) == unfold(phone).amax(-1))
    away_edge = unfold(edge).amin(-1) >= cfg.boundary_seconds
    acoustic_fraction = unfold(acoustic).float().mean(-1)
    acoustic_ok = acoustic_fraction >= cfg.minimum_acoustic_fraction
    jump = source.diff(dim=-1).abs().amax(-1)
    jump_ok = jump <= cfg.maximum_jump_cents
    frequencies, polynomial, weight, regression, gram, dual, left_dual, right_dual = (
        value.to(f0.device) for value in _cpu_bank(window, dt, cfg.search_min_hz,
                                                cfg.search_max_hz, cfg.frequency_step_hz))
    # 先减均值再解趋势，避免绝对音分偏置扩大FP32的抵消误差。
    centered = source - source.mean(-1, keepdim=True)
    trend = (centered @ regression.T) @ polynomial.T
    residual = centered - trend
    energy = (residual.square() * weight).sum(-1)
    coefficients = torch.einsum('bkw,fcw->bkfc', residual, dual)
    fitted_energy = torch.einsum('bkfc,fcd,bkfd->bkf', coefficients, gram, coefficients).clamp_min(0.)
    best_energy, best = fitted_energy.max(-1)
    rate = frequencies[best]
    chosen = coefficients.gather(-2, best[..., None, None].expand(*best.shape, 1, 2)).squeeze(-2)
    extent = chosen.square().sum(-1).sqrt()
    fit = (best_energy / energy.clamp_min(1e-8)).clamp(0., 1.)
    distant = (frequencies[None, None] - rate[..., None]).abs() >= max(.75, 1. / (window * dt))
    runner_up = torch.where(distant, fitted_energy, 0.).amax(-1)
    peak_contrast = ((best_energy - runner_up) / best_energy.clamp_min(1e-8)).clamp(0., 1.)
    near_peak = fitted_energy >= .9 * best_energy[..., None]
    low = torch.where(near_peak, frequencies, float('inf')).amin(-1)
    high = torch.where(near_peak, frequencies, -float('inf')).amax(-1)
    rate_uncertainty = .5 * (high - low) + .5 * cfg.frequency_step_hz
    left_coeff = torch.einsum('bkw,bkcw->bkc', centered, left_dual[best])
    right_coeff = torch.einsum('bkw,bkcw->bkc', centered, right_dual[best])
    left_extent = left_coeff.square().sum(-1).sqrt()
    right_extent = right_coeff.square().sum(-1).sqrt()
    phase_cosine = ((left_coeff * right_coeff).sum(-1)
                    / (left_extent * right_extent).clamp_min(1e-8)).clamp(-1., 1.)
    half_ratio = torch.maximum(left_extent, right_extent) / torch.minimum(left_extent, right_extent).clamp_min(1e-6)
    coherent = ((phase_cosine >= math.cos(cfg.maximum_half_phase_radians))
                & (half_ratio <= cfg.maximum_half_amplitude_ratio))
    extent_uncertainty = ((energy - best_energy).clamp_min(0.).sqrt()
                          + .5 * (left_extent - right_extent).abs())
    cycles = rate * (window - 1) * dt
    slow_range = trend.amax(-1) - trend.amin(-1)
    # 只容忍FP32反解单边幅度的毫音分级舍入，不能把240等带外信号裁成标签。
    extent_roundoff = 1e-3
    enough_energy = ((extent >= cfg.minimum_extent_cents - extent_roundoff)
                     & (extent <= 200. + extent_roundoff))
    enough_cycles = cycles >= cfg.min_cycles
    in_range = (rate > cfg.search_min_hz) & (rate <= 12.)
    spectral_ok = ((fit >= cfg.minimum_fit) & (peak_contrast >= cfg.minimum_peak_contrast)
                   & (rate_uncertainty <= cfg.maximum_rate_uncertainty_hz))
    trend_ok = slow_range <= cfg.maximum_trend_range_cents
    context = all_valid & same_note & same_phone & away_edge & acoustic_ok & jump_ok
    support = (context & enough_energy & enough_cycles & in_range & spectral_ok & coherent & trend_ok)
    # 直音必须具有独立正证据：长窗近乎无残差且没有可辨的窄带周期。
    # 弱但相干的周期不当作直音，也不强标extent=0；它保持未知。
    straight = (context & (energy.sqrt() <= cfg.straight_maximum_rms_cents)
                & (slow_range <= cfg.straight_maximum_trend_range_cents) & ~spectral_ok)
    # 恢复联合拟合的慢趋势，消除先拟合多项式时吸入的正弦分量。
    local_time = (torch.arange(window, device=f0.device).float() - (window - 1) / 2.) * dt
    angles = 2. * math.pi * rate[..., None] * local_time
    raw_sinusoid = chosen[..., :1] * angles.sin() + chosen[..., 1:] * angles.cos()
    joint_slow = trend - (raw_sinusoid @ regression.T) @ polynomial.T + source.mean(-1, keepdim=True)
    slow_windows = torch.where(support[..., None], joint_slow, trend + source.mean(-1, keepdim=True))
    residual_windows = source - slow_windows

    confidence = torch.where(support, fit * peak_contrast * phase_cosine.clamp_min(0.) * acoustic_fraction, 0.)
    # 无支持处的0仅占位；loss严格使用supported，绝不把它训练成零颤音标签。
    clean = lambda value: torch.where(support, value, 0.)
    rejected = {'invalid_context': ~all_valid, 'note_boundary': ~same_note, 'phone_boundary': ~same_phone,
        'note_edge': ~away_edge, 'acoustic': ~acoustic_ok, 'pitch_jump': ~jump_ok,
        'extent': ~enough_energy, 'cycles': ~enough_cycles, 'rate_range': ~in_range,
        'spectrum': ~spectral_ok, 'half_incoherence': ~coherent, 'slow_glide': ~trend_ok}
    counts = {'vibrato_windows': support.new_tensor(support.numel(), dtype=torch.long),
              'vibrato_supported_windows': support.sum(), 'vibrato_rejected_windows': (~support).sum(),
              'vibrato_short_sequences': support.new_tensor(0, dtype=torch.long),
              'vibrato_straight_windows': straight.sum()}
    counts.update({'vibrato_reject_' + key: value.sum() for key, value in rejected.items()})
    return {'schema': 'chaosinger.vibrato_evidence.v1', 'profile_id': cfg.profile_id(),
        'evidence_scope': 'window_local', 'global_stationarity': 'not_evaluated', 'rate_hz': clean(rate),
        'extent_cents': clean(extent.clamp_max(200.)), 'supported': support, 'confidence': confidence,
        'rate_uncertainty_hz': clean(rate_uncertainty), 'extent_uncertainty_cents': clean(extent_uncertainty),
        'window_frames': window, 'hop_frames': hop, 'input_frames': frames, 'config': asdict(cfg),
        'straight_supported': straight, 'window_smooth_cents': slow_windows,
        'window_residual_cents': residual_windows, 'counts': counts, 'diagnostics': {'candidate_rate_hz': rate, 'candidate_extent_cents': extent,
            'fit_fraction': fit, 'peak_contrast': peak_contrast, 'cycles': cycles,
            'half_phase_cosine': phase_cosine, 'half_amplitude_ratio': half_ratio,
            'trend_range_cents': slow_range, 'maximum_jump_cents': jump,
            'acoustic_fraction': acoustic_fraction}}


def _log_extent_error(current, target, beta):
    """版本2固定的相对幅度尺度；先取原窗口均值，再比较归一log1p。

    5c和200c是本版本写定的尺度，不新增配置或可调超参。不减去观测不确定度，
    不对预测clamp，因而在零附近不引入免罚区；tanh精确饱和仍遵循真实链式导数。
    掩码、目标detach、原质量及类别归一全部由原调用方保持。
    """
    normalizer = math.log1p(200. / 5.)
    return F.smooth_l1_loss(torch.log1p(current / 5.) / normalizer,
                            torch.log1p(target / 5.) / normalizer,
                            beta=beta, reduction='none')


def vibrato_evidence_losses(predicted_rate_hz, predicted_extent_cents, evidence, *, beta=.1,
                           target_revision=0):
    """按窗口比较物理rate/extent，独立返回两个可反传标量及detach计数。

    预测用同一窗口的均值，与局部平稳观测对应；版本0/1除以公开轴尺度12/200。
    支持与质量/不确定性均来自原录音且detach，不能被预测自行调整以降低损失。
    无支持不产生标签；梯度只流入预测，F0、掩码、选频和质量均不反传。
    版本2只把extent换为固定log1p相对误差，rate沿用版本1。
    tanh精确饱和造成零参数梯度的问题仍须主线独立处理，本helper不伪造反向。
    """
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta <= 0.:
        raise ValueError('颤音辅助beta必须为有限正数')
    if type(target_revision) is not int or target_revision not in (0, 1, 2):
        raise ValueError('颤音目标版本只支持0、1或2')
    if (predicted_rate_hz.ndim != 2 or predicted_rate_hz.shape != predicted_extent_cents.shape
            or predicted_rate_hz.shape[1] != evidence['input_frames']
            or predicted_rate_hz.device != predicted_extent_cents.device
            or not predicted_rate_hz.is_floating_point() or not predicted_extent_cents.is_floating_point()):
        raise ValueError('预测颤音必须为同设备同形浮点[B,T]的Hz/单边cents')
    supported = evidence['supported'].detach()
    if supported.shape[0] != predicted_rate_hz.shape[0] or supported.device != predicted_rate_hz.device:
        raise ValueError('颤音观测与预测批维或设备不一致')
    if supported.shape[1] == 0:
        zero = (predicted_rate_hz.float().sum() + predicted_extent_cents.float().sum()) * 0.
        return zero, zero, dict(evidence['counts'])
    window, hop = evidence['window_frames'], evidence['hop_frames']
    confidence = torch.where(supported, evidence['confidence'].detach(), 0.)
    denominator = confidence.sum().clamp_min(1.)
    def compare(prediction, target, uncertainty, scale):
        current = prediction.float().unfold(1, window, hop).mean(-1)
        current = torch.where(supported, current, 0.)
        # 版本0仅供历史回放。新版不确定性由固定原录音质量权重表达，
        # 不允许预测一进入宽区间便失去幅度/频率纠正梯度。
        if target_revision == 2 and scale == 200.:
            # 旧helper也采用同一幅度公式；rate仍精确沿用版本1的直接目标。
            error = _log_extent_error(current, torch.where(supported, target.detach(), 0.), beta)
        else:
            difference = (current - torch.where(supported, target.detach(), 0.)).abs()
            outside = ((difference - uncertainty.detach()).clamp_min(0.) if target_revision == 0
                       else difference) / scale
            error = F.smooth_l1_loss(outside, torch.zeros_like(outside), beta=beta, reduction='none')
        return (error * confidence).sum() / denominator
    rate = compare(predicted_rate_hz, evidence['rate_hz'], evidence['rate_uncertainty_hz'], 12.)
    extent = compare(predicted_extent_cents, evidence['extent_cents'], evidence['extent_uncertainty_cents'], 200.)
    return rate, extent, dict(evidence['counts'])


@torch.no_grad()
def observations(batch, dt, *, config=None):
    """主线入口：原batch→相位无关观测，所有目标/支持/质量均detach。

    返回平滑音分和残差的[B,T]与[B,K,W]两种视图。只在独立证据支持的
    颤音或直音窗重建base+slide目标；其余帧保持未知，不能用占位零监督。
    原note_midi只作绝对F0到谱面偏移的单位转换，不制造颤音真值。
    F0调制不以单韵母分类为条件：此入口不消费analysis_stable_vowel。
    同token、同音符、连续有声/非休止和独立声学共识仍全部保留。
    """
    for name in ('frame_mask', 'note_rest', 'voiced'):
        if batch[name].dtype != torch.bool:
            raise ValueError(name + ' 必须为布尔张量')
    # 复用原F0监督入口，避免共享规则更新后局部公式发生漂移。
    mask = supervision_mask(batch)
    acoustic = batch.get('analysis_masks')
    acoustic = None if acoustic is None else acoustic[..., 4]
    evidence = extract_vibrato_evidence(batch['f0'], batch['voiced'], mask,
        batch['note_phase'], batch['note_duration'], seconds_per_frame=dt,
        note_rest=batch['note_rest'], note_midi=batch['note_midi'], mel2ph=batch.get('mel2ph'),
        acoustic_mask=acoustic, config=config)
    b, frames = batch['f0'].shape
    window, hop = evidence['window_frames'], evidence['hop_frames']
    straight = evidence['straight_supported']
    voiced_vibrato = evidence['supported']
    selected = voiced_vibrato | straight
    evidence.update(fit_supported=voiced_vibrato, extent_supported=selected,
                    rate_supported=voiced_vibrato)
    extent_confidence = torch.where(straight,
        evidence['diagnostics'].get('acoustic_fraction', torch.ones_like(evidence['confidence'])),
        evidence['confidence'])
    evidence['extent_confidence'] = extent_confidence
    evidence['extent_uncertainty_cents'] = torch.where(straight,
        torch.full_like(evidence['extent_uncertainty_cents'], evidence['config']['straight_maximum_rms_cents']),
        evidence['extent_uncertainty_cents'])
    if selected.shape[1] == 0:
        zero = batch['f0'].detach().float().new_zeros((b, frames))
        evidence['counts'].update({name: zero.new_tensor(0, dtype=torch.long) for name in
            ('vibrato_extent_windows', 'vibrato_rate_windows', 'vibrato_fit_windows', 'vibrato_smooth_frames')})
        evidence.update(smooth_cents=zero, residual_cents=zero.clone(),
            smooth_supported_frames=zero.bool(), fit_supported_frames=zero.bool(),
            smooth_frame_weight=zero.clone())
        return evidence
    note_offset = (batch['note_midi'].detach().float() - 69.) * 100.
    smooth = evidence['window_smooth_cents'] - note_offset.unfold(1, window, hop)
    evidence['window_smooth_cents'] = smooth
    # Hann重叠相加仅构造独立目标，不引入B*T*T或频率×窗口×帧的巨大张量。
    weight = torch.hann_window(window, periodic=False, device=smooth.device)
    confidence = extent_confidence
    weights = weight * (selected.float() * confidence)[..., None]
    positions = (torch.arange(selected.shape[1], device=smooth.device)[:, None] * hop
                 + torch.arange(window, device=smooth.device)[None])
    indices = positions.reshape(1, -1).expand(b, -1)
    count = smooth.new_zeros((b, frames)).scatter_add(1, indices, weights.reshape(b, -1))
    numerator = smooth.new_zeros((b, frames)).scatter_add(1, indices,
        (torch.where(selected[..., None], smooth, 0.) * weights).reshape(b, -1))
    frame_smooth = numerator / count.clamp_min(1e-8)
    original = (1200. * torch.log2(batch['f0'].detach().float().clamp_min(1e-8) / 440.) - note_offset)
    fit_count = smooth.new_zeros((b, frames)).scatter_add(1, indices,
        (weight * voiced_vibrato.float()[..., None]).reshape(b, -1))
    evidence.update(fit_supported_frames=fit_count > 0., smooth_cents=frame_smooth,
        residual_cents=torch.where(count > 0., original - frame_smooth, 0.),
        smooth_supported_frames=count > 0., smooth_frame_weight=count)
    evidence['counts'].update(vibrato_extent_windows=selected.sum(),
        vibrato_rate_windows=voiced_vibrato.sum(), vibrato_fit_windows=voiced_vibrato.sum(),
        vibrato_smooth_frames=(count > 0.).sum())
    return evidence


def _speaker_class_risk(error, confidence, periodic, straight, supported, speaker_ids):
    """speaker内按原质量归一各类，再等权平均实际存在的类和speaker。

    批内同speaker的所有句/窗口合并；不把每句误当一位speaker。B×B身份矩阵
    只做批内聚合，不按speaker标签最大值分配内存，也不取CPU标量或unique。
    首行代表每位speaker一次；缺类不补伪标签、无支持speaker不进入分母。
    """
    confidence = confidence.detach()
    valid = supported.detach() & (confidence > 0.)
    masks = torch.stack((periodic.detach() & valid, straight.detach() & valid), -1)
    weights = torch.where(masks, confidence.unsqueeze(-1), 0.)
    numerator = (error.unsqueeze(-1) * weights).sum(1)
    denominator = weights.sum(1)
    same = speaker_ids[:, None] == speaker_ids[None, :]
    # 每行是对应speaker的全批两类质量和；矩阵只含0/1固定身份。
    groups = same.to(error.dtype)
    numerator = groups @ numerator
    denominator = groups @ denominator
    present = denominator > 0.
    class_risk = numerator / torch.where(present, denominator, torch.ones_like(denominator))
    per_speaker = class_risk.sum(-1) / present.sum(-1).clamp_min(1)
    positions = torch.arange(speaker_ids.shape[0], device=speaker_ids.device)
    earlier = positions[None, :] < positions[:, None]
    first = ~(same & earlier).any(-1)
    active = first & present.any(-1)
    return (per_speaker * active).sum() / active.sum().clamp_min(1)


def _extent_class_mean(error, confidence, periodic, straight, supported, balance_revision,
                       speaker_ids=None):
    """只依据固定原观测计量幅度风险，不让预测修改样本权重。

    版本0原样重放历史混合均值。版本1先在每类内以质量求均值，
    再按该类有正质量的窗口数占比合并，因此不会把两类强制改成各半，
    也不会因周期拟合的质量分数天然较小而额外削弱整个周期类。
    缺失类、全未知批均为可反传零；无CPU取标量或额外GPU同步。
    """
    confidence = confidence.detach()
    supported = supported.detach()
    if balance_revision == 0:
        weight = torch.where(supported, confidence, 0.)
        return (error * weight).sum() / weight.sum().clamp_min(1.)
    if balance_revision == 2:
        return _speaker_class_risk(error, confidence, periodic, straight, supported, speaker_ids)
    periodic = periodic.detach() & supported & (confidence > 0.)
    straight = straight.detach() & supported & (confidence > 0.)
    numerator, count = error.sum() * 0., error.new_zeros(())
    for selected in (periodic, straight):
        weight = torch.where(selected, confidence, 0.)
        number = selected.sum().to(error.dtype)
        numerator = numerator + number * (error * weight).sum() / weight.sum().clamp_min(1e-8)
        count = count + number
    return numerator / count.clamp_min(1.)


def phase_invariant_losses(output, obs, *, beta=.2, parameter_beta=.05, target_revision=0,
        balance_revision=0, speaker_ids=None,
        healthy_rate_lower_hz=1., healthy_rate_upper_hz=11.5):
    """主线训练入口：稳定长窗上解最优a*sin(phase)+b*cos(phase)。

    必需输出base_cents、transition_cents、vibrato_phase（弧度[B,T]）。
    rate/extent优先读取vibrato_rate_hz/vibrato_extent_cents；否则从state
    的10/11轴按公开范围解码。主线可传实际慢包络与cycle幅度，避免语义错位。
    五项分别返回，由主线显式加权，不能与旧逐帧振动对齐项重复计量。
    beta=.2只用于100cents单位的base+slide；版本0/1的parameter_beta=.05用于
    extent/200与rate/12，分别对应10cents和0.6Hz；版本2幅度使用相对log坐标。
    原解析最小二乘拟合保持不变。balance版本2仅对幅度风险先等权类再等权speaker，
    需要显式speaker_ids；其它损失、观测和质量权重的来源保持原样。

    Gram解加各向同性微小ridge；常数相位旋转只旋转最优a,b，不改变拟合及
    幅度。残差最小二乘直接向phase及其rate积分路径提供梯度。extent另有
    非零一阶幅度梯度；当预测相位尚不能解释录音时，回退到独立观测幅度，
    防止错误频率的低投影幅度再把extent压零。该回退比例会显式报告。
    目标版本0保全历史免罚区；版本1直接向观测幅度/频率收敛。检测器的
    6cents入窗门槛不是模型可输出6cents颤音的容忍带。质量权重来自原录音
    且不可学习，不把未校准质量分数称为标签正确概率；不确定度继续保留。
    版本2仅将幅度换成log1p(E/5)/log1p(200/5)的相对误差，rate沿用版本1；
    不减不确定度或增加预测clamp。直音目标仍为0，不赋予固定频率。
    rate_health只约束直音上的宽区间，应由主线给远小于主目标的权重。
    """
    if (not isinstance(beta, (int, float)) or isinstance(beta, bool) or not math.isfinite(beta)
            or beta <= 0. or isinstance(parameter_beta, bool)
            or not isinstance(parameter_beta, (int, float)) or not math.isfinite(parameter_beta)
            or parameter_beta <= 0.
            or not 0. <= healthy_rate_lower_hz < healthy_rate_upper_hz <= 12.):
        raise ValueError('相位无关辅助beta/健康区间无效')
    if type(target_revision) is not int or target_revision not in (0, 1, 2):
        raise ValueError('相位无关颤音目标版本只支持0、1或2')
    if type(balance_revision) is not int or balance_revision not in (0, 1, 2):
        raise ValueError('颤音分类质量归一版本只支持0、1或2')
    phase = output['vibrato_phase']
    rate = output.get('vibrato_rate_hz')
    extent = output.get('vibrato_extent_cents')
    if rate is None:
        rate = (output['state'][..., 10].float() + 1.) * 6.
    if extent is None:
        extent = (output['state'][..., 11].float() + 1.) * 100.
    base = output['base_cents'].float() + output['transition_cents'].float()
    tensors = (phase, rate, extent, base)
    if any(value.shape != base.shape or value.device != base.device or not value.is_floating_point()
           for value in tensors) or base.shape != obs['smooth_cents'].shape:
        raise ValueError('phase、rate、extent与base+slide须为同形同设备浮点[B,T]')
    if base.device != obs['supported'].device:
        raise ValueError('相位无关观测与模型输出必须在同一设备')
    if balance_revision == 2:
        # 仅新版需要真实身份；旧0/1不读取或校验该新增参数，保持调用兼容。
        if (not isinstance(speaker_ids, torch.Tensor) or speaker_ids.dtype != torch.int64
                or speaker_ids.shape != base.shape[:1] or speaker_ids.device != base.device):
            raise ValueError('balance revision2的speaker_ids必须是同设备int64[B]张量')
    with torch.autocast(device_type=base.device.type, enabled=False):
        return _phase_losses(phase.float(), rate.float(), extent.float(), base, obs, beta, parameter_beta,
                             target_revision, balance_revision,
                             healthy_rate_lower_hz, healthy_rate_upper_hz, speaker_ids)


def _phase_losses(phase, rate, extent, base, obs, beta, parameter_beta, target_revision, balance_revision,
                  healthy_lower, healthy_upper, speaker_ids=None):
    # 即使整批无支持，也保留到各预测分支的可反传零，不调用backward或修改.grad。
    zero = (phase.sum() + rate.sum() + extent.sum() + base.sum()) * 0.
    losses = {key: zero for key in ('base_slide', 'residual_fit', 'extent', 'rate', 'rate_health')}
    metrics = {name: value.detach() for name, value in obs['counts'].items()}
    metrics.update({key: base.detach().new_tensor(0.) for key in
        ('vibrato_projected_extent_windows', 'vibrato_fallback_extent_windows',
         'vibrato_projection_explained', 'vibrato_projection_extent_cents')})
    if obs['supported'].shape[1] == 0:
        return losses, metrics
    window, hop = obs['window_frames'], obs['hop_frames']
    selected = obs['smooth_supported_frames'].detach()
    target = torch.where(selected, obs['smooth_cents'].detach(), 0.) / 100.
    predicted = torch.where(selected, base, 0.) / 100.
    error = F.smooth_l1_loss(predicted, target, beta=beta, reduction='none')
    losses['base_slide'] = error.sum() / selected.sum().clamp_min(1)
    fit_support = obs['fit_supported'].detach()
    extent_support = obs['extent_supported'].detach()
    straight = obs['straight_supported'].detach()
    confidence = obs['extent_confidence'].detach()
    weight = torch.hann_window(window, periodic=False, device=phase.device)
    weight = weight / weight.sum()
    phase_windows = phase.unfold(1, window, hop)
    sine, cosine = phase_windows.sin(), phase_windows.cos()
    sine = sine - (sine * weight).sum(-1, keepdim=True)
    cosine = cosine - (cosine * weight).sum(-1, keepdim=True)
    residual = obs['window_residual_cents'].detach()
    residual = residual - (residual * weight).sum(-1, keepdim=True)
    rhs_a = (residual * sine * weight).sum(-1)
    rhs_b = (residual * cosine * weight).sum(-1)
    g11 = (sine.square() * weight).sum(-1)
    g22 = (cosine.square() * weight).sum(-1)
    g12 = (sine * cosine * weight).sum(-1)
    ridge = 1e-6 * (g11 + g22).detach() + 1e-8
    g11, g22 = g11 + ridge, g22 + ridge
    determinant = (g11 * g22 - g12.square()).clamp_min(1e-16)
    a = (g22 * rhs_a - g12 * rhs_b) / determinant
    b = (g11 * rhs_b - g12 * rhs_a) / determinant
    fitted = a[..., None] * sine + b[..., None] * cosine
    fit_error = ((residual - fitted).square() * weight).sum(-1)
    original_energy = (residual.square() * weight).sum(-1)
    explained = (1. - fit_error / original_energy.clamp_min(1e-8)).clamp(0., 1.)
    fitted_extent = (a.square() + b.square() + 1e-12).sqrt()
    # 掩码只由原观测决定，不能让模型通过改变phase/支持率来逃避整项监督。
    fit_weight = torch.where(fit_support, confidence, 0.)
    losses['residual_fit'] = (fit_error / 10000. * fit_weight).sum() / fit_weight.sum().clamp_min(1.)
    compatible = (fit_support & (explained.detach() >= .7) & (fitted_extent.detach() <= 200. + 1e-3))
    measured_extent = obs['extent_cents'].detach()
    amplitude_target = torch.where(compatible, fitted_extent.detach().clamp_max(200.), measured_extent)
    amplitude_target = torch.where(straight, 0., amplitude_target)
    uncertainty = obs['extent_uncertainty_cents'].detach()
    uncertainty = torch.where(straight, uncertainty.new_full(uncertainty.shape,
        obs['config']['straight_maximum_rms_cents']), uncertainty)
    current_extent = extent.unfold(1, window, hop).mean(-1)
    if target_revision == 2:
        # 只替换幅度误差的坐标，不改拟合/回退目标、选窗、质量或类别平衡。
        extent_error = _log_extent_error(current_extent, amplitude_target, parameter_beta)
    else:
        # 历史0/1保留原运算顺序和梯度，不能用代数化简替代数值回放。
        extent_difference = (current_extent - amplitude_target).abs()
        extent_outside = ((extent_difference - uncertainty).clamp_min(0.) if target_revision == 0
                          else extent_difference) / 200.
        extent_error = F.smooth_l1_loss(extent_outside, torch.zeros_like(extent_outside), beta=parameter_beta, reduction='none')
    losses['extent'] = _extent_class_mean(extent_error, confidence, fit_support,
        straight, extent_support, balance_revision, speaker_ids)
    current_rate = rate.unfold(1, window, hop).mean(-1)
    rate_difference = (current_rate - obs['rate_hz'].detach()).abs()
    rate_outside = ((rate_difference - obs['rate_uncertainty_hz'].detach()).clamp_min(0.)
                    if target_revision == 0 else rate_difference) / 12.
    rate_error = F.smooth_l1_loss(rate_outside, torch.zeros_like(rate_outside), beta=parameter_beta, reduction='none')
    losses['rate'] = (rate_error * fit_weight).sum() / fit_weight.sum().clamp_min(1.)
    health = ((healthy_lower - current_rate).clamp_min(0.).square()
              + (current_rate - healthy_upper).clamp_min(0.).square()) / 144.
    losses['rate_health'] = torch.where(straight, health, 0.).sum() / straight.sum().clamp_min(1)
    metrics.update(vibrato_projected_extent_windows=compatible.sum(),
        vibrato_fallback_extent_windows=(fit_support & ~compatible).sum(),
        vibrato_projection_explained=(explained.detach() * fit_weight).sum() / fit_weight.sum().clamp_min(1.),
        vibrato_projection_extent_cents=(fitted_extent.detach() * fit_weight).sum() / fit_weight.sum().clamp_min(1.))
    return losses, metrics
