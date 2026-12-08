"""v3 统一录音特征 API：真实观测、F0 轨迹与独立物理监督。

时间网格为 floor(samples/hop)，起点是录音采样点零。原始 observations 的
无监督维/低质量维保留 NaN+False；网络目标使用零占位和独立零权重，两者
不能混称。动态使用自然对数 RMS，频带比使用 dB，macro 按亚帧交错 pos/neg/rms。
"""
from __future__ import annotations

from basics.phonemes import DEFAULT_GLOBAL_PHONEMES, resolve_phoneme_key
from dataclasses import replace
from typing import Mapping
import numpy as np

from preprocessing.oral_projection import OralProjectionConfig, project_oral_actions, valid_runs
from preprocessing.vr_separator import Separator, extract_vr_hf
from preprocessing.v3_contract import (ObservationContract, V3Analyzer,
    load_observation_contract, positive_int)

DYNAMICS_NAMES = ('dyn_log_rms', 'dyn_velocity', 'dyn_sf_ring')
ONSET_FEATURE_NAMES = ('onset_glide_cents', 'onset_attack_slope',
                       'onset_glottal_stiffness', 'onset_breathy_ratio')
MACRO_NAMES = tuple(f'macro_{kind}_env_{sub}' for sub in range(4) for kind in ('pos', 'neg', 'rms'))
ALIGNMENT_KEYS = frozenset(('tokens', 'token_durations', 'token_mask', 'mel2ph',
    'speaker_id', 'language_id', 'frame_mask', 'audio_frame_mask', 'phone_mask', 'note_mask',
    'note_midi', 'note_rest', 'note_duration', 'note_phase', 'phone_phase', 'note_id'))


def _clock(length, times, period=.01):
    clock = np.arange(length, dtype=np.float64) * period if times is None else np.asarray(times, dtype=np.float64)
    if (clock.shape != (length,) or not length or not np.isfinite(clock).all()
            or (clock < 0).any() or (np.diff(clock) <= 0).any()):
        raise ValueError('分析时标必须非负、有限、严格递增且与输出帧数一致')
    return clock


def align_observations(values, weights, mask, source_times, target_times):
    """双端均有效才插值；不向尾部外推，不把 NaN 或缺口填成真值。"""
    values, weights, mask = np.asarray(values), np.asarray(weights), np.asarray(mask)
    if values.ndim == 1:
        values, weights, mask = values[:, None], weights[:, None], mask[:, None]
    if values.ndim != 2 or weights.shape != values.shape or mask.shape != values.shape or mask.dtype != np.bool_:
        raise ValueError('插值输入需要同形状 [T,D] 的值、权重与 bool mask')
    times = _clock(len(values), source_times)
    right = np.searchsorted(times, target_times, side='left')
    clipped = np.minimum(right, len(times) - 1)
    exact = (right < len(times)) & np.isclose(times[clipped], target_times, atol=1e-10, rtol=0)
    left = np.where(exact, clipped, right - 1)
    inside = (left >= 0) & (right < len(times))
    left = np.clip(left, 0, len(times) - 1)
    right = clipped
    denominator = times[right] - times[left]
    alpha = np.divide(target_times - times[left], denominator,
        out=np.zeros(len(target_times)), where=denominator > 0)[:, None]
    good = mask[left] & mask[right] & inside[:, None]
    cleaned = np.where(mask & np.isfinite(values), values, 0).astype(np.float64)
    result = (1 - alpha) * cleaned[left] + alpha * cleaned[right]
    score = (1 - alpha) * weights[left] + alpha * weights[right]
    return np.where(good, result, 0).astype(np.float32), np.where(good, score, 0).astype(np.float32), good


def _delta(values, mask, *, lag: int, period: float, boundary=None):
    """固定 30--80ms 支持的一阶速度，不跨失效帧或语义边界。"""
    values = np.asarray(values, dtype=np.float64)
    result = np.zeros(len(values), dtype=np.float32)
    good = np.zeros(len(values), dtype=bool)
    lag = max(1, lag)
    for a, b in valid_runs(mask, boundary):
        if b - a > lag:
            result[a + lag:b] = (values[a + lag:b] - values[a:b - lag]) / (lag * period)
            good[a + lag:b] = True
    return result, good


def waveform_features(waveform, sample_rate, hop_size=512, *, minimum_rms_dbfs: float = -65.):
    """录音直接提取动态三轴和 4x3 宏观包络，不涉及分析器伪标签。"""
    sr, hop = positive_int(sample_rate, 'sample_rate'), positive_int(hop_size, 'hop_size')
    wave = np.asarray(waveform, dtype=np.float64)
    if wave.ndim != 1 or not len(wave) or not np.isfinite(wave).all() or hop % 4:
        raise ValueError('宏观包络要求有限单声道波形，hop_size 必须能被 4 整除')
    frames = len(wave) // hop
    if not frames:
        raise ValueError('音频不足一个真实完整 hop，不能补造训练帧')
    # 每个 macro 帧覆盖 [t*hop,(t+1)*hop)，四个完整亚帧均不依赖零填充。
    blocks = wave[:frames * hop].reshape(frames, 4, hop // 4)
    macro = np.stack((np.maximum(blocks, 0).max(axis=2),
        np.maximum(-blocks, 0).max(axis=2), np.sqrt(np.mean(blocks ** 2, axis=2))), axis=-1)
    macro = macro.reshape(frames, 12).astype(np.float32)
    # 以采样点零为中心的短时能量，边缘只统计真实录音样本。
    width = max(hop, round(.04 * sr))
    centers = np.arange(frames) * hop
    left, right = np.maximum(0, centers - width // 2), np.minimum(len(wave), centers + (width + 1) // 2)
    prefix = np.r_[0., np.cumsum(wave * wave)]
    rms = np.sqrt(np.maximum(0, prefix[right] - prefix[left]) / np.maximum(right - left, 1))
    log_rms = np.log(np.maximum(rms, 1e-6)).astype(np.float32)
    if (isinstance(minimum_rms_dbfs, (bool, np.bool_))
            or not isinstance(minimum_rms_dbfs, (int, float, np.integer, np.floating))
            or not np.isfinite(minimum_rms_dbfs) or not -120 <= minimum_rms_dbfs <= 0):
        raise ValueError('minimum_rms_dbfs 必须是 [-120,0] 内的有限 dBFS 阈值')
    # 仅控制真实信号监督门，不改变波形、能量目标或已有动态／宏观包络单位。
    signal_threshold = 10 ** (minimum_rms_dbfs / 20)
    signal = rms >= signal_threshold
    velocity, velocity_mask = _delta(log_rms, np.ones(frames, bool),
        lag=max(1, round(.06 * sr / hop)), period=hop / sr)
    # 分批频谱避免长录音构造 T*2048 的大矩阵；不借助 GPU 或训练依赖。
    fft_size = 2048
    padded = np.pad(wave, (fft_size // 2, fft_size // 2))
    windows = np.lib.stride_tricks.sliding_window_view(padded, fft_size)
    window = np.hanning(fft_size)
    freq = np.fft.rfftfreq(fft_size, 1 / sr)
    low, ring = (freq >= 100) & (freq <= 1000), (freq >= 2400) & (freq <= 4500)
    ring_db = np.zeros(frames, dtype=np.float32)
    ring_mask = np.zeros(frames, dtype=bool)
    if sr / 2 >= 4500 and low.any() and ring.any():
        for start in range(0, frames, 256):
            stop = min(frames, start + 256)
            power = np.abs(np.fft.rfft(windows[centers[start:stop]] * window, axis=1)) ** 2
            low_energy, ring_energy = power[:, low].sum(axis=1), power[:, ring].sum(axis=1)
            good = (low_energy > 1e-12) & signal[start:stop]
            ring_db[start:stop] = np.where(good, 10 * np.log10(
                np.maximum(ring_energy, 1e-12) / np.maximum(low_energy, 1e-12)), 0)
            ring_mask[start:stop] = good
    dynamic = np.column_stack((log_rms, velocity, ring_db)).astype(np.float32)
    dynamic_mask = np.column_stack((np.ones(frames, bool), velocity_mask, ring_mask))
    return {'dynamics': dynamic, 'dynamics_mask': dynamic_mask,
        'dynamics_weight': dynamic_mask.astype(np.float32), 'macro_env': macro,
        'macro_mask': np.ones_like(macro, dtype=bool), 'macro_weight': np.ones_like(macro),
        'signal_mask': signal}


def _align_pitch(pitch, target_times, source_times, *, voiced_threshold=.5, min_mass=.15):
    """ONNX 只提供周期清晰度与极性门控；完全不读取其 F0 输出。"""
    required = ('voicing_probability', 'local_probability_mass', 'valid_frames')
    if not isinstance(pitch, Mapping) or not set(required) <= pitch.keys():
        raise ValueError(f'pitch 辅助门控需要有效输出 {required}')
    probability, mass = (np.asarray(pitch[k], dtype=np.float64) for k in required[:2])
    valid = np.asarray(pitch['valid_frames'])
    if valid.dtype != np.bool_ or valid.ndim != 1 or any(v.shape != valid.shape for v in (probability, mass)):
        raise ValueError('pitch 辅助输出必须为同形一维值和 bool valid_frames')
    times = _clock(len(valid), source_times)
    logit = np.asarray(pitch.get('voicing_logit', np.log(np.maximum(probability, 1e-6))
        - np.log(np.maximum(1 - probability, 1e-6))), dtype=np.float64)
    if logit.shape != valid.shape:
        raise ValueError('voicing_logit 原生帧数不符')
    good = (valid & np.isfinite(probability) & np.isfinite(mass) & np.isfinite(logit)
             & (probability >= 0) & (probability <= 1) & (mass >= 0) & (mass <= 1))
    vals = np.column_stack((probability, mass, logit))
    aligned, _, aligned_mask = align_observations(vals, np.ones_like(vals),
        np.broadcast_to(good[:, None], vals.shape), times, target_times)
    return {'voicing_probability': aligned[:, 0], 'local_probability_mass': aligned[:, 1],
        'voicing_logit': aligned[:, 2], 'valid_frames': aligned_mask.all(axis=1)}


def _align_rmvpe(rmvpe, target_times, source_times=None):
    """RMVPE 独立帧轴；仅在相邻有效有声点间插值，绝不跨清音或缺测补真值。

    基础 voiced 使用最近原生帧，F0 使用 log2 域插值。无声帧可以具有有效的
    voiced=False 标签，而 F0 本身保持零及独立 False mask；不以 ONNX 置信或
    波形静音门槛重写 RMVPE 决策。confidence 若存在只用于监督权重。
    """
    required = {'f0_hz', 'voiced', 'valid_frames'}
    if not isinstance(rmvpe, Mapping) or not required <= rmvpe.keys():
        raise ValueError('连续 F0/voiced 必须显式来自 RMVPE，禁止回退 pitch.onnx')
    f0 = np.asarray(rmvpe['f0_hz'], dtype=np.float64)
    voiced, valid = np.asarray(rmvpe['voiced']), np.asarray(rmvpe['valid_frames'])
    if f0.ndim != 1 or voiced.dtype != np.bool_ or valid.dtype != np.bool_ or voiced.shape != f0.shape or valid.shape != f0.shape or len(f0) < 2:
        raise ValueError('RMVPE 输出必须为同形一维 F0 与 bool voiced/valid_frames')
    times = rmvpe.get('frame_times_s', source_times)
    if times is None:
        raise ValueError('RMVPE 必须显式提供 frame_times_s，不能猜测原生 hop')
    times = _clock(len(f0), times)
    if not np.isfinite(f0[valid]).all() or (f0[valid] < 0).any() or (voiced[valid] & (f0[valid] <= 0)).any():
        raise ValueError('RMVPE 有效有声帧必须有正有限 F0')
    confidence = np.asarray(rmvpe.get('confidence', np.ones(len(f0))), dtype=np.float64)
    if confidence.shape != f0.shape or not np.isfinite(confidence).all() or (confidence < 0).any() or (confidence > 1).any():
        raise ValueError('RMVPE confidence 必须是同帧 [0,1] 分数')
    if np.array_equal(times, target_times):
        # Mendel 的正式提取器已完成目标帧对齐；保留其逐值结果，避免二次重采样。
        mask = valid & voiced & (confidence > 0)
        return {'f0_hz': np.where(mask, f0, 0).astype(np.float32),
            'log2_f0_hz': np.where(mask, np.log2(np.maximum(f0, 1e-10)), 0).astype(np.float32),
            'f0_mask': mask, 'f0_weight': np.where(mask, confidence, 0).astype(np.float32),
            'voiced': voiced & valid, 'valid_frames': valid.copy()}
    right = np.searchsorted(times, target_times, side='left').clip(1, len(times) - 1)
    left = right - 1
    nearest = np.where(target_times - times[left] <= times[right] - target_times, left, right)
    supported = (target_times >= times[0]) & (target_times <= times[-1]) & valid[nearest]
    target_voiced = voiced[nearest] & supported
    logf, weight, mask = align_observations(np.log2(np.maximum(f0, 1e-10)),
        np.where(valid & voiced, confidence, 0), valid & voiced, times, target_times)
    fmask = mask[:, 0] & target_voiced
    result = {'f0_hz': np.where(fmask, np.exp2(logf[:, 0]), 0).astype(np.float32),
        'log2_f0_hz': np.where(fmask, logf[:, 0], 0).astype(np.float32),
        'f0_mask': fmask, 'f0_weight': np.where(fmask, weight[:, 0], 0).astype(np.float32),
        'voiced': target_voiced, 'valid_frames': supported}
    return result


def f0_trajectory_labels(f0, valid, *, frame_period_s, note_midi=None, note_ids=None,
                         note_mask=None, note_rest=None):
    """从有效实测 F0 分离随时间演化的颤音；绝不使用 obs[3/4]。

    base/transition 是相对谱面 MIDI 的音分偏差；缺少谱面时这两项没有真值。
    rate/extent 来自连续段 3--9Hz 的带通及解析信号；短段、边界和低幅度
    速率不确定区域退出监督。三条分量在可用谱面帧精确加回实测音分偏差。
    """
    from scipy.signal import butter, sosfiltfilt, hilbert
    from scipy.ndimage import median_filter, uniform_filter1d
    f0, valid = np.asarray(f0, dtype=np.float64), np.asarray(valid, dtype=bool)
    n, dt = len(f0), frame_period_s
    if dt <= 0 or not np.isfinite(dt) or 1 / dt <= 18:
        raise ValueError('颤音轨迹需要大于 18 Hz 的有效帧率')
    if f0.shape != valid.shape or f0.ndim != 1:
        raise ValueError('F0 轨迹与掩码形状不符')
    ids = np.zeros(n, dtype=np.int64) if note_ids is None else np.asarray(note_ids)
    if ids.shape != (n,):
        raise ValueError('note_ids 必须为 [T]')
    voiced = valid & np.isfinite(f0) & (f0 > 0)
    cents = np.where(voiced, 1200 * np.log2(np.maximum(f0, 1e-10) / 440.) + 6900., 0)
    vibrato, rate, extent = (np.zeros(n, dtype=np.float64) for _ in range(3))
    vib_mask, rate_mask = np.zeros(n, bool), np.zeros(n, bool)
    sos = butter(3, (3., 9.), btype='bandpass', fs=1 / dt, output='sos')
    minimum = max(32, int(np.ceil(.55 / dt)))
    edge = max(2, int(np.ceil(.12 / dt)))
    for a, b in valid_runs(voiced, ids):
        if b - a < minimum or b - a <= 2 * edge:
            continue
        # 先去线性趋势，避免滑音斜坡在滤波边缘变成假颤音。
        t = np.arange(b - a, dtype=np.float64) * dt
        trend = np.polyval(np.polyfit(t, cents[a:b], 1), t)
        band = sosfiltfilt(sos, cents[a:b] - trend)
        analytic = hilbert(band)
        amplitude = uniform_filter1d(np.abs(analytic), size=max(1, round(.05 / dt)), mode='nearest')
        instantaneous = np.gradient(np.unwrap(np.angle(analytic)), dt) / (2 * np.pi)
        instantaneous = median_filter(instantaneous, size=max(1, round(.07 / dt) // 2 * 2 + 1), mode='nearest')
        interior = slice(a + edge, b - edge)
        vibrato[a:b] = band
        extent[interior] = amplitude[edge:-edge]
        vib_mask[interior] = True
        good = (amplitude[edge:-edge] >= 3.) & (instantaneous[edge:-edge] >= 3.) & (instantaneous[edge:-edge] <= 9.)
        rate[interior] = np.where(good, instantaneous[edge:-edge], 0)
        rate_mask[interior] = good
    # 速率未知时不伪造中性值。振动轨迹仍保留有效带通；边缘退出颤音幅度监督。
    base, transition = np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
    pitch_mask = np.zeros(n, bool)
    if note_midi is not None:
        midi = np.asarray(note_midi, dtype=np.float64)
        known = np.ones(n, bool) if note_mask is None else np.asarray(note_mask, dtype=bool)
        rest = np.zeros(n, bool) if note_rest is None else np.asarray(note_rest, dtype=bool)
        if any(v.shape != (n,) for v in (midi, known, rest)):
            raise ValueError('谱面 MIDI/known/rest 必须为同形 [T]')
        pitch_mask = voiced & known & ~rest & np.isfinite(midi)
        offset = cents - 100 * midi
        for a, b in valid_runs(pitch_mask, ids):
            base[a:b] = np.median(offset[a:b])
            transition[a:b] = offset[a:b] - base[a:b] - vibrato[a:b]
    return {'base_cents': base.astype(np.float32), 'transition_cents': transition.astype(np.float32),
        'pitch_decomposition_mask': pitch_mask, 'vibrato_cents': vibrato.astype(np.float32),
        'vibrato_cents_mask': vib_mask, 'vibrato_rate_hz': rate.astype(np.float32),
        'vibrato_rate_mask': rate_mask, 'vibrato_extent_cents': extent.astype(np.float32),
        'vibrato_extent_mask': vib_mask}


def _onset_features(times, onsets, pitch, dynamics, obs, quality, observation_mask, dt):
    """只在显式音符/元音起点后 [0,150ms) 标注，不把片段起点当成起音。"""
    n = len(times)
    target, weight = np.zeros((n, 4), np.float32), np.zeros((n, 4), np.float32)
    mixture, mix_weight = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
    window = np.zeros(n, bool)
    slope, slope_mask = _delta(dynamics[:, 0], np.ones(n, bool), lag=1, period=dt)
    cq = np.where(observation_mask[:, 2], obs[:, 2], 0)
    rise, rise_mask = _delta(cq, observation_mask[:, 2], lag=1, period=dt,
        boundary=pitch['voiced'].astype(np.int8))
    pair = observation_mask[:, 5:9] & observation_mask[:, 9:13]
    pq = np.where(pair, np.minimum(quality[:, 5:9], quality[:, 9:13]), 0)
    denominator = pq.sum(axis=1)
    contrast = np.divide((np.where(pair, obs[:, 5:9] - obs[:, 9:13], 0) * pq).sum(axis=1),
        denominator, out=np.zeros(n), where=denominator > 0)
    for i, start in enumerate(onsets):
        end = min(start + .150, onsets[i + 1]) if i + 1 < len(onsets) else start + .150
        selected = (times >= start - 1e-10) & (times < end - 1e-10)
        window |= selected
        # 只有窗口真正起点存在有效 F0，才有相对滑音的参考值；不能从后续元音倒填气起音。
        initial = np.flatnonzero(selected)
        if not len(initial):
            continue
        anchor = initial[0]
        fm = selected & pitch['f0_mask']
        if pitch['f0_mask'][anchor]:
            target[fm, 0] = 1200 * (pitch['log2_f0_hz'][fm] - pitch['log2_f0_hz'][anchor])
            weight[fm, 0] = pitch['f0_weight'][fm]
        am = selected & slope_mask
        target[am, 1], weight[am, 1] = slope[am], 1.
        gm = selected & rise_mask & (denominator > 0) & pitch['valid_frames'] & pitch['auxiliary_valid_frames']
        # 下式是观测驱动的工程声学比重，不是已校准生理刚度/气流百分比。
        evidence = contrast / 12. + np.clip(rise, -20, 20) / 10.
        stiffness = 1. / (1. + np.exp(-np.clip(evidence, -30, 30)))
        breathy = 1. / (1. + np.exp(np.clip(contrast / 12., -30, 30)))
        target[gm, 2], target[gm, 3] = stiffness[gm], breathy[gm]
        q = np.minimum(quality[:, 2], np.divide(denominator, np.maximum(pair.sum(axis=1), 1)))
        weight[gm, 2], weight[gm, 3] = q[gm], q[gm]
        scores = np.column_stack((-np.abs(evidence), -evidence, evidence))
        scores -= scores.max(axis=1, keepdims=True)
        probability = np.exp(scores)
        probability /= probability.sum(axis=1, keepdims=True)
        mixture[gm] = probability[gm]
        mix_weight[gm] = q[gm, None]
    return {'onset_features': target, 'onset_features_weight': weight, 'onset_features_mask': weight > 0,
        'onset': mixture, 'onset_weight': mix_weight, 'onset_mask': mix_weight > 0, 'onset_window_mask': window}


def _state_targets(values, weights):
    """按主项目当前 v3 唯一32维合同编码；超范围目标退出而不是静默裁真值。"""
    from basics.contract import STATE_FIELDS, STATE_DIM
    if STATE_DIM != 32:
        raise ValueError('v3 物理状态宽度必须显式为32')
    missing = {f.name for f in STATE_FIELDS} - values.keys()
    if missing:
        raise ValueError(f'预处理未提供物理项：{sorted(missing)}')
    target, mask_weight, raw = [], [], []
    for field in STATE_FIELDS:
        x, w = np.asarray(values[field.name]), np.asarray(weights[field.name])
        good = np.isfinite(x) & np.isfinite(w) & (w > 0) & (x >= field.lower) & (x <= field.upper)
        encoded = 2 * (np.where(good, x, field.lower) - field.lower) / (field.upper - field.lower) - 1
        target.append(np.where(good, encoded, 0))
        raw.append(np.where(good, x, 0))
        mask_weight.append(np.where(good, w, 0))
    return {'physical_targets': np.stack(target, axis=1).astype(np.float32),
        'physical_weights': np.stack(mask_weight, axis=1).astype(np.float32),
        'physical_values': np.stack(raw, axis=1).astype(np.float32),
        'physical_mask': np.stack(mask_weight, axis=1) > 0}


def extract_features(waveform, sample_rate: int, *, observations=None, quality_scores=None,
        valid_frames=None, pitch=None, rmvpe=None, rmvpe_times_s=None, analyzer: V3Analyzer | None = None,
        vr_separator: Separator | None = None,
        contract: ObservationContract | None = None, analyzer_times_s=None, pitch_times_s=None,
        hop_size: int = 512, source_sample_rate: int | None = None, source_bandlimit_hz: float | None = None,
        alignment: Mapping | None = None, note_onsets_s=None, vowel_onsets_s=None,
        oral_config: OralProjectionConfig | None = None, mel=None, include_mel: bool = True,
        include_waveform: bool = True, minimum_rms_dbfs: float = -65.,
        min_observation_quality: float | None = None) -> dict[str, np.ndarray]:
    """统一 API；RMVPE 是 F0/voiced 唯一来源，ONNX 只负责观察和辅助门控。

    ``alignment`` 的键按 ALIGNMENT_KEYS 白名单透传并检查。没有谱面时不造
    base/transition 或 onset 真值；构造正式训练缓存应提供完整原始对齐。
    传入预重采样音频时必须保留 source_sample_rate，避免对原始低带宽音频
    因上采样而虚构 6--20kHz 监督。所有返回目标都有 mask 或 weights。
    ``vr_separator`` 实现 separate(waveform, sample_rate) 双轨接口；未注入时
    使用项目真实 VR，测试必须显式提供替身。HF8 不消费 analyzer 的旧高频列。
    ``minimum_rms_dbfs`` 控制真实信号门；``min_observation_quality`` 通过
    ``OralProjectionConfig(min_quality=...)`` 控制 analyzer 观测门。两者不混为一项。
    """
    sr, hop = positive_int(sample_rate, 'sample_rate'), positive_int(hop_size, 'hop_size')
    wave = np.asarray(waveform)
    if wave.ndim != 1 or not np.issubdtype(wave.dtype, np.floating) or not np.isfinite(wave).all():
        raise ValueError('waveform 必须是有限的一维浮点单声道')
    frames = len(wave) // hop
    if not frames:
        raise ValueError('音频不足一个真实完整 hop')
    oral_config = oral_config or OralProjectionConfig()
    if min_observation_quality is not None:
        # pipeline 的 analysis.min_observation_quality 只改变观测质量门，
        # 其余口腔投影阈值沿用显式 oral_config，避免两套配置互相覆盖。
        oral_config = replace(oral_config, min_quality=min_observation_quality)
    contract = contract or (analyzer.contract if analyzer is not None else load_observation_contract())
    if any(v is None for v in (observations, quality_scores, valid_frames, pitch)):
        if any(v is not None for v in (observations, quality_scores, valid_frames, pitch)):
            raise ValueError('预计算观察/质量/有效性/pitch 必须一起给出，不能混搭来源')
        analyzer = analyzer or V3Analyzer()
        output = analyzer.observe(wave, sr)
        observations, quality_scores, valid_frames, pitch = (output[k] for k in ('observations', 'quality_scores', 'valid_frames', 'pitch'))
    observed, quality, omask = contract.mask(observations, quality_scores, valid_frames,
                                            min_quality=oral_config.min_quality)
    source_rate = sr if source_sample_rate is None else positive_int(source_sample_rate, 'source_sample_rate')
    times = np.arange(frames, dtype=np.float64) * hop / sr
    aligned, oq, omask = align_observations(observed, quality, omask,
        _clock(len(observed), analyzer_times_s), times)
    result = waveform_features(wave, sr, hop, minimum_rms_dbfs=minimum_rms_dbfs)
    signal = result['signal_mask']
    vr = extract_vr_hf(wave, sr, vr_separator=vr_separator, hop_size=hop,
        source_sample_rate=source_rate, source_bandlimit_hz=source_bandlimit_hz,
        signal_mask=signal)
    # 先完整替换原始 119 槽中的 HF8 值／权重／有效性，再统一计算口腔与起音。
    # VR 的有效频带独立为 1.0 权重；analyzer 空值、低质量或时间缺口不能抹掉真实双轨测量。
    aligned[:, 5:13], oq[:, 5:13], omask[:, 5:13] = vr['values'], vr['weights'], vr['mask']
    omask &= signal[:, None]
    oq = np.where(omask, oq, 0).astype(np.float32)
    observed = np.where(omask, aligned, np.nan).astype(np.float32)
    auxiliary = _align_pitch(pitch, times, pitch_times_s,
        voiced_threshold=oral_config.voiced_threshold, min_mass=oral_config.min_pitch_mass)
    auxiliary['valid_frames'] &= signal
    measured = _align_rmvpe(rmvpe, times, rmvpe_times_s)
    # 共用给起音的字典保留 RMVPE voiced/F0 与 ONNX 周期概率，两个有效域独立。
    measured['auxiliary_valid_frames'] = auxiliary['valid_frames']
    measured.update({key: auxiliary[key] for key in ('voicing_probability', 'local_probability_mass', 'voicing_logit')})
    supplied = {} if alignment is None else dict(alignment)
    if set(supplied) - ALIGNMENT_KEYS:
        raise ValueError(f'不接受旧状态/未知对齐键：{sorted(set(supplied) - ALIGNMENT_KEYS)}')
    for name, value in supplied.items():
        value = np.asarray(value)
        if value.dtype.hasobject or (np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all()):
            raise ValueError(f'对齐 {name} 包含对象或非有限值')
        if name in ('speaker_id', 'language_id'):
            if value.ndim != 0 or not np.issubdtype(value.dtype, np.integer) or value < 0:
                raise ValueError(f'{name} 必须是非负整数标量')
        elif name not in ('tokens', 'token_durations', 'token_mask') and value.shape != (frames,):
            raise ValueError(f'{name} 必须匹配 floor(samples/hop) 的 [T] 时轴')
        result[name] = value.copy()
    frame_mask = np.asarray(result.get('frame_mask', np.ones(frames, bool)))
    if frame_mask.dtype != np.bool_:
        raise ValueError('frame_mask 必须为 bool [T]')
    result['frame_mask'] = frame_mask
    result.setdefault('audio_frame_mask', np.ones(frames, bool))
    result.setdefault('note_mask', np.full(frames, 'note_midi' in result, dtype=bool))
    result.setdefault('note_rest', np.ones(frames, bool) if 'note_midi' not in result else np.zeros(frames, bool))
    ids = np.asarray(result.get('note_id', np.zeros(frames, np.int64)))
    if 'note_id' not in result and 'note_midi' in result:
        change = np.r_[True, np.diff(result['note_midi']) != 0]
        if 'note_phase' in result:
            change |= np.r_[False, np.diff(result['note_phase']) < -1e-6]
        change |= np.r_[False, np.diff(result['note_rest'].astype(np.int8)) != 0]
        ids = np.cumsum(change).astype(np.int64)
    result['note_id'] = ids
    result.update(f0_trajectory_labels(measured['f0_hz'], measured['f0_mask'], frame_period_s=hop / sr,
        note_midi=result.get('note_midi'), note_ids=ids, note_mask=result['note_mask'], note_rest=result['note_rest']))
    result.update(project_oral_actions(observed, oq, omask, pitch=auxiliary,
        frame_period_s=hop / sr, contract=contract, config=oral_config, signal_mask=signal))
    onsets = []
    for sequence in (note_onsets_s, vowel_onsets_s):
        if sequence is not None:
            array = np.asarray(sequence, dtype=np.float64)
            if array.ndim != 1 or not np.isfinite(array).all() or (array < 0).any():
                raise ValueError('起音时刻必须为非负有限一维秒数')
            onsets.extend(array.tolist())
    if note_onsets_s is None and 'note_phase' in result and 'note_duration' in result:
        # 通过原谱面的相位反推真实起点；切片中途的延音不能误标成新起音。
        for a, b in valid_runs(result['note_mask'] & ~result['note_rest'], ids):
            start = float(times[a] - result['note_phase'][a] * result['note_duration'][a])
            if start >= -1e-7:
                onsets.append(max(0., start))
    onsets = sorted(set(round(t, 8) for t in onsets if t < len(wave) / sr))
    result.update(_onset_features(times, onsets, measured, result['dynamics'], observed, oq, omask, hop / sr))
    result.update({'f0': measured['f0_hz'].astype(np.float32), 'voiced': measured['voiced'],
        'f0_mask': measured['f0_mask'], 'f0_weight': measured['f0_weight'].astype(np.float32),
        'voicing_probability': measured['voicing_probability'], 'local_probability_mass': measured['local_probability_mass'],
        'voiced_mask': measured['valid_frames'], 'pitch_mask': auxiliary['valid_frames'],
        'f0_source_revision': np.array(1, np.int64), 'observations': observed, 'observation_quality': oq,
        'observation_mask': omask, 'frame_times_s': times,
        'schema_version': np.array(3, np.int64), 'sample_rate': np.array(sr, np.int64),
        'source_sample_rate': np.array(source_rate, np.int64), 'hop_size': np.array(hop, np.int64)})
    # 独立可解释的9维观测方便 loss 使用；不向网络输入含 NaN 的原始矩阵。
    acoustic_indices = [2, *range(5, 13)]
    result['acoustic_observations'] = np.where(omask[:, acoustic_indices], observed[:, acoustic_indices], 0)
    result['acoustic_weights'] = oq[:, acoustic_indices]
    values, weights = {}, {}
    for name in ('f0', 'base_cents', 'transition_cents', 'vibrato_cents', 'voiced',
                 'voicing_probability', 'local_probability_mass', 'vibrato_rate_hz', 'vibrato_extent_cents'):
        values[name] = result[name]
    weights.update(f0=result['f0_weight'], base_cents=result['pitch_decomposition_mask'].astype(np.float32),
        transition_cents=result['pitch_decomposition_mask'].astype(np.float32),
        vibrato_cents=result['vibrato_cents_mask'].astype(np.float32),
        voiced=result['voiced_mask'].astype(np.float32), voicing_probability=result['pitch_mask'].astype(np.float32),
        local_probability_mass=result['pitch_mask'].astype(np.float32),
        vibrato_rate_hz=result['vibrato_rate_mask'].astype(np.float32),
        vibrato_extent_cents=result['vibrato_extent_mask'].astype(np.float32))
    for name, index in [('egg_contact_quotient', 2),
        *[(f'hf_harmonic_db_{i}', 5 + i) for i in range(4)],
        *[(f'hf_aperiodic_db_{i}', 9 + i) for i in range(4)]]:
        result[name] = np.where(omask[:, index], observed[:, index], 0).astype(np.float32)
        values[name], weights[name] = result[name], oq[:, index]
    for i, name in enumerate(ONSET_FEATURE_NAMES):
        values[name], weights[name] = result['onset_features'][:, i], result['onset_features_weight'][:, i]
        result[name] = values[name]
    for i, name in enumerate(('onset_balanced', 'onset_breathy', 'onset_glottal')):
        values[name], weights[name] = result['onset'][:, i], result['onset_weight'][:, i]
    for i, name in enumerate(DYNAMICS_NAMES):
        values[name], weights[name] = result['dynamics'][:, i], result['dynamics_weight'][:, i]
        result[name] = values[name]
    from preprocessing.oral_projection import ORAL_AXES
    for i, name in enumerate(ORAL_AXES):
        values[name], weights[name] = result['oral_projection'][:, i], result['oral_weight'][:, i]
    result.update(_state_targets(values, {k: v * frame_mask for k, v in weights.items()}))
    if mel is not None:
        mel = np.asarray(mel, dtype=np.float32)
        if mel.ndim != 2 or mel.shape[0] != frames or not np.isfinite(mel).all():
            raise ValueError('mel 必须为有限 [T,M] 且与真实音频网格一致')
        result['mel'] = mel.copy()
    elif include_mel:
        import torch
        from utils.audio import AudioSpec, MelSpectrogram
        spec = AudioSpec(sample_rate=sr, hop_size=hop, fmax=min(16000., sr / 2))
        with torch.inference_mode():
            result['mel'] = MelSpectrogram(spec)(torch.from_numpy(wave.astype(np.float32)).unsqueeze(0))[0].numpy()
    if include_waveform:
        result['waveform'] = np.ascontiguousarray(wave, dtype=np.float32)
    return {k: np.ascontiguousarray(v) if np.asarray(v).ndim else np.asarray(v) for k, v in result.items()}


def alignment_from_events(phone_events, note_events, *, num_samples: int, vocabulary: Mapping,
        speaker_id: int, language_id: int, language: str, sample_rate=44100, hop_size=512,
        time_offset_s=0., global_phonemes=DEFAULT_GLOBAL_PHONEMES) -> dict[str, np.ndarray]:
    """将只读原始事件转换成基础时轴；保持源音符相位与元音起拍。

    vocabulary 显式提供规范键；全局裸键跨语种共享 ID。零时长事件不造帧；
    未覆盖区域 mask 退出；重叠事件拒绝。切片中的延音使用源起点/源时长，
    不把片段首帧重新解释为起音，也不读取任何旧扩展特征。
    """
    sr, hop = positive_int(sample_rate, 'sample_rate'), positive_int(hop_size, 'hop_size')
    positive_int(num_samples, 'num_samples')
    if not np.isfinite(time_offset_s) or time_offset_s < 0:
        raise ValueError('time_offset_s 必须为非负有限数')
    for value in (speaker_id, language_id):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError('歌手/语言 ID 必须是显式非负整数')
    frames = num_samples // hop
    if not frames:
        raise ValueError('事件时轴不能从不足一帧的音频构造')
    times = time_offset_s + np.arange(frames) * hop / sr
    end_time = time_offset_s + num_samples / sr
    result = {'speaker_id': np.array(speaker_id, np.int64), 'language_id': np.array(language_id, np.int64)}
    for kind, events in (('phone', phone_events), ('note', note_events)):
        selected_events = []
        previous_end = -np.inf
        for event in events:
            start, end, duration = (float(event[k]) for k in ('start', 'end', 'duration'))
            if (not np.isfinite([start, end, duration]).all() or start < 0 or duration < 0
                    or end < start or abs(end - start - duration) > 1e-6):
                raise ValueError(f'{kind} 原始事件起止/时长不一致')
            if duration == 0:
                continue
            if start < previous_end - 1e-7:
                raise ValueError(f'{kind} 原始事件存在重叠或乱序')
            previous_end = end
            if end > time_offset_s and start < end_time:
                selected_events.append(event)
        mask = np.zeros(frames, bool)
        phase = np.zeros(frames, np.float32)
        index = np.zeros(frames, np.int64)
        for number, event in enumerate(selected_events):
            chosen = (times >= event['start'] - 1e-10) & (times < event['end'] - 1e-10)
            mask |= chosen
            # 边界容差选帧在浮点误差下可能略微小于 0 或大于 1，夹紧到合法区间 [0, 1]。
            phase[chosen] = np.clip((times[chosen] - event['start']) / event['duration'], 0.0, 1.0)
            index[chosen] = number + 1
        result[kind + '_mask'] = mask
        result[kind + '_phase'] = phase
        if kind == 'phone':
            keys = [resolve_phoneme_key(language, event['label'], global_phonemes) for event in selected_events]
            if not keys or any(k not in vocabulary for k in keys):
                raise ValueError('原始音素缺少显式 vocabulary ID，不能填未知音素')
            result['tokens'] = np.asarray([vocabulary[k] for k in keys], np.int64)
            result['token_mask'] = np.ones(len(keys), bool)
            result['mel2ph'] = index
            result['token_durations'] = np.bincount(index, minlength=len(keys) + 1)[1:].astype(np.int64)
        else:
            result['note_id'] = index
            result['note_midi'] = np.zeros(frames, np.float32)
            result['note_rest'] = np.ones(frames, bool)
            result['note_duration'] = np.zeros(frames, np.float32)
            for number, event in enumerate(selected_events):
                chosen = mask & (index == number + 1)
                rest = event['rest']
                if not isinstance(rest, (bool, np.bool_)):
                    raise ValueError('note.rest 必须是显式 bool')
                if not rest and (event.get('midi') is None or not np.isfinite(event['midi'])):
                    raise ValueError('非休止音符必须含有限 MIDI')
                result['note_midi'][chosen] = 0 if rest else event['midi']
                result['note_rest'][chosen] = rest
                result['note_duration'][chosen] = event['duration']
    result['frame_mask'] = result['phone_mask'] & result['note_mask']
    result['audio_frame_mask'] = np.ones(frames, bool)
    return result
