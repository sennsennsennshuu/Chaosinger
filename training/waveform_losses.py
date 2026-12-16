"""v3录音域监督：多尺度谱、谐波谷底、周期气声与双极性亚帧包络。

逐窗与GT比较；禁止把固定峰谷比、接触商或调制率强加给所有唱法。padding和
清辅音不参与有声谐波目标，避免以降噪指标吞掉真实气口。所有计算保留VJP。
"""
from __future__ import annotations
from contextvars import ContextVar
from functools import lru_cache
import torch
from torch.nn import functional as F

# CUDA 图捕获期间不能读取主机标量。仅在构造训练专用图时收集校验结果，
# 每次重放后按原调用顺序在返回损失前检查。其他线程与普通入口仍立即抛错。
_capture_finite = ContextVar('aco_waveform_finite', default=None)


def _require_finite(is_target):
    if is_target:
        raise ValueError('有效有声 GT 波形含 NaN/Inf，禁止填零伪造有限目标')
    raise FloatingPointError('有效有声预测/观测波形含 NaN/Inf，禁止关闭监督')


def macro_envelopes(waveform, subhop=128):
    blocks = waveform.unfold(-1,subhop,subhop)
    return torch.stack((blocks.clamp_min(0).amax(-1),(-blocks).clamp_min(0).amax(-1),
                        (blocks.square().mean(-1)+1e-10).sqrt()),-1)


def weighted_mean(values,mask):
    weight = mask.to(values.dtype)
    while weight.ndim<values.ndim:
        weight = weight.unsqueeze(-1)
    return (torch.where(weight>0,values,torch.zeros_like(values))*weight).sum()/weight.expand_as(values).sum().clamp_min(1)


@lru_cache(maxsize=32)
def _hann_window(size, device, dtype):
    """按长度、实际设备和精度复用有界窗表，不持有任何训练计算图。

    验证可能先在 inference_mode 下填缓存；显式关闭该模式才能让随后训练的
    STFT 安全保存此常量用于 VJP，避免把 inference tensor 带进反向图。
    """
    with torch.inference_mode(False), torch.no_grad():
        return torch.hann_window(size, device=device, dtype=dtype)


def clear_hann_window_cache():
    """释放所有窗表引用；训练器关闭或更换设备后可主动归还缓存占用。"""
    _hann_window.cache_clear()


def _spectrum(waveform,size,step):
    window = _hann_window(size, waveform.device, waveform.dtype)
    return torch.stft(F.pad(waveform,(size//2,size//2)),size,step,
        window=window,center=False,return_complex=True).abs().clamp_min(1e-7).transpose(1,2)


def _visible(sample_mask,size,step):
    return F.pad(sample_mask,(size//2,size//2)).unfold(-1,size,step).all(-1)


def multiresolution_stft(predicted,target,sample_mask,sizes=(256,512,1024,2048,4096)):
    # 必须先屏蔽再做 FFT；在谱损失出口乘零无法消除 NaN 的反向污染。
    predicted = _clean_audio(predicted, sample_mask)
    target = _clean_audio(target, sample_mask)
    terms=[]
    for size in sizes:
        step=size//4
        p,y=_spectrum(predicted,size,step),_spectrum(target,size,step)
        visible=_visible(sample_mask,size,step)
        terms.append(weighted_mean((p.log()-y.log()).abs(),visible)
            +weighted_mean((p-y).abs(),visible)/weighted_mean(y,visible).clamp_min(1e-5))
    return sum(terms)/len(terms)


def _clean_audio(waveform, sample_mask):
    """无效样点先替换为常数零，半精度分析提升到 FP32，FP64 保持不变。"""
    clean = torch.where(sample_mask & torch.isfinite(waveform), waveform, 0.)
    return clean if clean.dtype == torch.float64 else clean.float()


def _paired_audio(predicted, target):
    """两侧共用分析精度，保留预测 VJP，标签在转换前断开梯度。

    F0 格点和谷底插值权重由同一条轨迹生成，必须与两侧幅度谱同精度。
    任一侧为 FP64 时保留双精度，否则统一用 FP32，避免半精度 FFT。
    """
    if not predicted.is_floating_point() or not target.is_floating_point():
        raise ValueError('预测和 GT 波形必须为浮点张量')
    dtype = torch.float64 if torch.float64 in (predicted.dtype, target.dtype) else torch.float32
    return predicted.to(dtype), target.detach().to(dtype)


def _harmonic_context(waveform, f0, voiced, frame_mask, sample_rate, hop, *, is_target=False):
    """先校验原始有声载荷，再由 GT 轨迹定义分析时轴；不清洗也不建立 FFT 图。

    有效有声样点上的预测 NaN/Inf 是模型数值故障，必须明确抛出异常；GT 的
    非有限样点同样不能伪造成零真值。检查发生在 F0 可测性筛选之前，不能让
    缺测 F0 或不完整短窗掩盖数值故障。padding、只读前文和清音不进入检查。
    """
    if (waveform.ndim != 2 or not waveform.is_floating_point()
            or frame_mask.ndim != 2 or frame_mask.dtype != torch.bool
            or voiced.dtype != torch.bool or voiced.shape != frame_mask.shape
            or f0.shape != frame_mask.shape or waveform.shape[0] != f0.shape[0]
            or type(hop) is not int or hop < 1 or waveform.shape[-1] != f0.shape[1] * hop
            or not sample_rate > 0):
        raise ValueError('有声波形分析要求等长浮点 [B,T*hop] 和 bool [B,T] 掩码')
    if any(value.device != waveform.device for value in (f0, voiced, frame_mask)):
        raise ValueError('波形、F0 与掩码必须位于同一设备')
    declared = (voiced & frame_mask).repeat_interleave(hop, 1)
    finite = torch.isfinite(torch.where(declared, waveform.detach(), 0.)).all()
    checks = _capture_finite.get()
    if checks is not None:
        checks.append((is_target, finite))
    elif not finite:
        _require_finite(is_target)
    # 与现有声码器的 40 Hz 下限一致；超出频谱可辨识范围的标签也不外推。
    label = f0.detach().to(dtype=torch.float64 if waveform.dtype == torch.float64 else torch.float32)
    active = voiced & frame_mask & torch.isfinite(label) & (label >= 40) & (label < sample_rate / 2)
    fundamental = torch.where(active, label, torch.full_like(label, 220.))
    # 支持域只由声明的 GT 清浊、时轴和 F0 决定，绝不依赖预测自身有限性。
    sample_mask = active.repeat_interleave(hop, 1)
    return fundamental, sample_mask


def _harmonic_input(waveform, f0, voiced, frame_mask, sample_rate, hop, *, is_target=False):
    """校验之后才净化无效区域；有限的有效样点保留原有 VJP。"""
    fundamental, sample_mask = _harmonic_context(
        waveform, f0, voiced, frame_mask, sample_rate, hop, is_target=is_target)
    return _clean_audio(waveform, sample_mask), fundamental, sample_mask


def _analysis_size(size):
    if type(size) is not int or size < 32 or size % 2:
        raise ValueError('分析窗长必须为不小于 32 的偶数')


def _cycle_statistics(waveform, f0, voiced, frame_mask, *, sample_rate, hop, size, envelope,
                      is_target=False):
    """按帧进行独立 FFT，禁止滤波跨过清辅音、前文或 padding 的边界。

    每帧只有整个分析窗都有效才参与；窗内补零到双倍长度，避免循环滤波把
    两端直接相接，相关区再避开两端 128 个样点。lag 保留小数，左右采样点
    均限制在同一窗内。局部去均值与分开钳制的方差避免静音 sqrt(0) VJP。
    """
    _analysis_size(size)
    clean, fundamental, sample_mask = _harmonic_input(
        waveform, f0, voiced, frame_mask, sample_rate, hop, is_target=is_target)
    frames = f0.shape[1]
    supported = _visible(sample_mask, size, hop)[:, :frames]
    blocks = F.pad(clean, (size // 2, size // 2)).unfold(-1, size, hop)[:, :frames]
    blocks = torch.where(supported[..., None], blocks, 0.)
    spectrum = torch.fft.rfft(blocks, n=2 * size)
    frequency = torch.fft.rfftfreq(2 * size, 1 / sample_rate, device=waveform.device)
    if envelope:
        band = (frequency >= 5000) & (frequency <= 11000)
        analytic = F.pad(spectrum * band * 2, (0, 2 * size - spectrum.shape[-1]))
        signal = torch.fft.ifft(analytic).abs()[..., :size]
        # 把帧并入 batch，只在各自窗内做平滑，绝不沿帧拼接后滤波。
        signal = F.avg_pool1d(signal.reshape(-1, 1, size), 33, 1, 16).reshape_as(blocks)
    else:
        signal = torch.fft.irfft(spectrum * (frequency <= 2000), n=2 * size)[..., :size]
    guard = min(128, size // 8)
    base = torch.arange(guard, size - guard, device=waveform.device, dtype=clean.dtype)
    lag = sample_rate / fundamental
    positions = base + lag[..., None]
    pairs = (positions < size - guard - 1) & supported[..., None]
    left = positions.floor().long().clamp(0, size - 1)
    right = (left + 1).clamp_max(size - 1)
    shifted = torch.lerp(signal.gather(-1, left), signal.gather(-1, right),
                         positions - positions.floor())
    a = signal[..., guard:size - guard]
    weight = pairs.to(clean.dtype)
    count = weight.sum(-1).clamp_min(1)
    a = a - (a * weight).sum(-1, keepdim=True) / count[..., None]
    b = shifted - (shifted * weight).sum(-1, keepdim=True) / count[..., None]
    aa, bb = (a.square() * weight).sum(-1) / count, (b.square() * weight).sum(-1) / count
    corr = (a * b * weight).sum(-1) / count
    corr = corr / (aa.clamp_min(1e-12).sqrt() * bb.clamp_min(1e-12).sqrt())
    supported = supported & (pairs.sum(-1) >= lag.ceil().clamp_min(2))
    valid = supported & (aa > 1e-12) & (bb > 1e-12)
    return torch.where(valid, corr.clamp(-1, 1), 0.), valid, supported


def lf_cycle_coherence(waveform, f0, voiced, frame_mask, *, sample_rate=44100, hop=512, size=4096):
    """H.1/H.3 公共接口：返回 [B,T] 低通周期相关度及 bool 有效标记。

    仅分析 <=2 kHz 骨架。整窗不完整、F0 无效或零方差静音返回 (0, False)，
    不把静音当作完美周期音；调用者必须用 valid 参与分层统计。
    """
    coherence, valid, _ = _cycle_statistics(waveform, f0, voiced, frame_mask,
        sample_rate=sample_rate, hop=hop, size=size, envelope=False)
    return coherence, valid


def lf_cycle_coherence_loss(predicted, target, f0, voiced, frame_mask, *, sample_rate=44100, hop=512):
    """只惩罚低于同窗 GT 的周期相关度；不强加 0.99 或其它绝对目标。"""
    predicted, target = _paired_audio(predicted, target)
    p, _, supported = _cycle_statistics(predicted, f0, voiced, frame_mask,
        sample_rate=sample_rate, hop=hop, size=4096, envelope=False)
    y, valid, _ = _cycle_statistics(target, f0, voiced, frame_mask,
        sample_rate=sample_rate, hop=hop, size=4096, envelope=False, is_target=True)
    excess = (y - p).clamp_min(0)
    # 预测为静音不能靠自己的零方差标记逃过 GT 监督；静音 GT 则无周期真值。
    return weighted_mean(F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction='none'),
                         supported & valid)


def hf_glottal_modulation(waveform, f0, voiced, frame_mask, *, sample_rate=44100, hop=512):
    """保留旧 [B] API，以局部有声窗计算 5–11 kHz 包络的亚样点周期相关。

    修复整句 FFT 跨无效区域的泄漏；零方差包络无有效相关观测。
    """
    corr, valid, _ = _cycle_statistics(waveform, f0, voiced, frame_mask,
        sample_rate=sample_rate, hop=hop, size=4096, envelope=True)
    count = valid.sum(-1).clamp_min(1)
    return (corr * valid).sum(-1) / count, valid.any(-1)


def _hf_modulation_loss(predicted, target, f0, voiced, frame_mask, sample_rate, hop):
    """先逐窗取误差再求均值，避免两段相反的调制错误在句级统计中抵消。

    有完整支持的预测静音按零相关与可测 GT 比较，不能自行退出监督。
    GT 包络无方差时没有可比的相关度，和低频周期项一样排除该窗。
    """
    p, _, supported = _cycle_statistics(predicted, f0, voiced, frame_mask,
        sample_rate=sample_rate, hop=hop, size=4096, envelope=True)
    y, valid, _ = _cycle_statistics(target, f0, voiced, frame_mask,
        sample_rate=sample_rate, hop=hop, size=4096, envelope=True, is_target=True)
    return weighted_mean((p - y).abs(), supported & valid)


def _spectral_analysis(waveform, f0, voiced, frame_mask, sample_rate, hop, size, *, is_target=False):
    """谱窗必须全部有声且有效；中心落在有声帧并不足以保证零泄漏。"""
    _analysis_size(size)
    clean, fundamental, sample_mask = _harmonic_input(
        waveform, f0, voiced, frame_mask, sample_rate, hop, is_target=is_target)
    frames = f0.shape[1]
    spectrum = _spectrum(clean, size, hop)[:, :frames]
    support = _visible(sample_mask, size, hop)[:, :frames]
    return spectrum, fundamental, support


def _peak_amplitudes(spectrum, frequency, fundamental, sample_rate, size):
    """在谐波邻域取峰，限制邻域宽度以免把相邻谐波并入 H1/H2。"""
    location = frequency * size / sample_rate
    centre = location.round().long()
    offsets = torch.arange(-1, 2, device=spectrum.device)
    indices = (centre[..., None] + offsets).clamp(0, spectrum.shape[-1] - 1)
    width = torch.maximum(torch.full_like(fundamental, sample_rate / size), fundamental * .10)
    width = torch.minimum(width, fundamental * .45)[..., None, None]
    near = ((indices * (sample_rate / size) - frequency[..., None]).abs() <= width)
    # 最近的 FFT 格点始终保留；其余格点必须仍属于当前谐波的邻域。
    near = near | (offsets == 0)
    selected = spectrum.gather(-1, indices.flatten(-2)).reshape_as(indices)
    return torch.where(near, selected, 0.).amax(-1).clamp_min(1e-7)


def _interpolated_amplitudes(spectrum, frequency, sample_rate, size):
    """半谐波谷采用线性插值，避免 F0 取整引起不连续格点切换。"""
    location = (frequency * size / sample_rate).clamp(0, spectrum.shape[-1] - 1)
    left = location.floor().long()
    right = (left + 1).clamp_max(spectrum.shape[-1] - 1)
    return torch.lerp(spectrum.gather(-1, left), spectrum.gather(-1, right), location - left)


def _band_mean(values, selected):
    """最后一维按真实同带谐波数量归一，不让宽带因格点多而压倒窄带。"""
    return torch.where(selected, values, 0.).sum(-1) / selected.sum(-1).clamp_min(1)


def _spectral_statistics(spectrum, fundamental, support, sample_rate, size):
    """共用谱统计，输出未作共振峰校正的声学代理，不冒认生理接触商。"""
    # 直接在设备上填常数，避免录图时发生从主机标量到 CUDA 的同步拷贝。
    db = 20 / torch.log(spectrum.new_full((), 10.))
    first_two = fundamental[..., None] * torch.arange(1, 3, device=spectrum.device)
    h1, h2 = _peak_amplitudes(spectrum, first_two, fundamental, sample_rate, size).unbind(-1)
    frequency = torch.arange(spectrum.shape[-1], device=spectrum.device) * (sample_rate / size)
    sf_band = (frequency >= 2400) & (frequency <= 4500)
    a3 = torch.where(sf_band, spectrum, 0.).amax(-1).clamp_min(1e-7)
    total_power = spectrum.square().sum(-1).clamp_min(1e-12)
    sf_power = (spectrum.square() * sf_band).sum(-1).clamp_min(1e-12)
    # 250 次谐波覆盖有效标签下限 40 Hz 的 10 kHz 上界。
    harmonic = torch.arange(1, 251, device=spectrum.device, dtype=spectrum.dtype)
    peaks_hz = fundamental[..., None] * harmonic
    valleys_hz = fundamental[..., None] * (harmonic + .5)
    peaks = _peak_amplitudes(spectrum, peaks_hz, fundamental, sample_rate, size)
    valleys = _interpolated_amplitudes(spectrum, valleys_hz, sample_rate, size)
    result = {'support': support,
        'valid': support & (total_power > 1e-10) & (2 * fundamental < sample_rate / 2) & sf_band.any(),
        'h1_h2_db': db * (h1.log() - h2.log()),
        'h1_a3_db': db * (h1.log() - a3.log()),
        'sf_db': .5 * db * (sf_power.log() - total_power.log())}
    band_data = []
    for name, low, high in (('2_4p5k', 2000, 4500), ('4p5_10k', 4500, 10000)):
        # 两个采样点必须同时属于该子带；4500 Hz 只归高带，Nyquist 外不算。
        selected = (peaks_hz >= low) & (valleys_hz < min(high, sample_rate / 2))
        if high == 10000:
            selected = (peaks_hz >= low) & (valleys_hz <= min(high, sample_rate / 2))
        valid = support & selected.any(-1) & (total_power > 1e-10)
        pvr = db * _band_mean(peaks.log() - valleys.log(), selected)
        result['pvr_' + name + '_db'] = torch.where(valid, pvr, 0.)
        result['valid_' + name] = valid
        band_data.append((valleys, selected, valid, pvr))
    for name in ('h1_h2_db', 'h1_a3_db', 'sf_db'):
        result[name] = torch.where(result['valid'], result[name], 0.)
    return result, band_data


def harmonic_spectral_statistics(waveform, f0, voiced, frame_mask, *, sample_rate=44100, hop=512, size=4096):
    """H.3 公共 [B,T] 统计：H1-H2、H1-A3、共振带能量占比与双带 PVR。

    所有幅值差均为 dB；sf_db 是 2.4–4.5 kHz 能量相对总谱能量的 dB。
    valid 为有完整有声支持且有能量的窗；PVR 应分别使用 valid_2_4p5k /
    valid_4p5_10k。support 只表示时轴支持，不保证有能量。无效值统一为零。
    """
    spectrum, fundamental, support = _spectral_analysis(
        waveform, f0, voiced, frame_mask, sample_rate, hop, size)
    return _spectral_statistics(spectrum, fundamental, support, sample_rate, size)[0]


def _spectral_pair_losses(predicted, target, f0, voiced, frame_mask, sample_rate, hop):
    """H.1 两类目标共用 2048/4096 谱，GT 干净度只作无梯度系数。"""
    predicted, target = _paired_audio(predicted, target)
    tilt_terms, valley_terms = [], []
    for size in (2048, 4096):
        p, fundamental, ps = _spectral_analysis(predicted, f0, voiced, frame_mask, sample_rate, hop, size)
        y, _, ys = _spectral_analysis(target, f0, voiced, frame_mask, sample_rate, hop, size,
                                    is_target=True)
        yp, ybands = _spectral_statistics(y, fundamental, ys, sample_rate, size)
        pp, pbands = _spectral_statistics(p, fundamental, ps, sample_rate, size)
        # 预测静音仍与有声 GT 比较，不能依赖预测能量掩码关闭监督。
        active = ps & yp['valid']
        differences = torch.stack([F.smooth_l1_loss(pp[name], yp[name], reduction='none')
            for name in ('h1_h2_db', 'h1_a3_db')], -1)
        # pp 的公开无效值会归零；这里恢复静音谱的 0 dB 比值，语义一致。
        tilt_terms.append(weighted_mean(differences, active))
        bands = []
        for (pv, selected, _pv_valid, _), (yv, _, valid, gt_pvr) in zip(pbands, ybands):
            excess = _band_mean((pv.log() - yv.log()).clamp_min(0), selected)
            weight = ((gt_pvr.detach() - 12.) / 14.).clamp(.25, 1.)
            # 权重必须乘入分子、不能同时放进归一分母，否则恒定权重会被抵消。
            bands.append(weighted_mean(excess * weight, ps & valid))
        valley_terms.append(sum(bands) / 2)
    return sum(tilt_terms) / len(tilt_terms), sum(valley_terms) / len(valley_terms)


def glottal_tilt_loss(predicted, target, f0, voiced, frame_mask, *, sample_rate=44100, hop=512):
    """2048/4096 点 H1-H2 与 H1-A3 相对同窗 GT 的 Smooth L1。"""
    return _spectral_pair_losses(predicted, target, f0, voiced, frame_mask, sample_rate, hop)[0]


def interharmonic_valley_loss(predicted, target, f0, voiced, frame_mask, *, sample_rate=44100, hop=512):
    """双带等权，只惩罚超出 GT 的谷底；GT PVR 决定 .25–1 的软门控。"""
    return _spectral_pair_losses(predicted, target, f0, voiced, frame_mask, sample_rate, hop)[1]


def relative_waveform_level(predicted, target, frame_mask, *, sample_rate=44100, hop=512):
    """比较真实录音与生成音频的短时响度、中高频能量及其相邻变化。

    直接使用已有声码器中心窗。按完整帧独立做 FFT，缺口和只读前文不参与
    任何频谱或差分；不按清浊筛掉字头。静音只惩罚多余能量，不要求复刻底噪。
    """
    if (frame_mask.dtype != torch.bool or frame_mask.ndim != 2 or predicted.shape != target.shape
            or predicted.shape != (frame_mask.shape[0], frame_mask.shape[1] * hop)):
        raise ValueError('相对响度要求波形严格对齐 bool [B,T] 有效帧')
    predicted, target = _paired_audio(predicted, target)
    window = _hann_window(hop, predicted.device, predicted.dtype)
    # 在正式 44.1 kHz / 512 上为 [12,70) 与 [70,210)，不跨帧填补标签。
    low, mid, top = (round(hz * hop / sample_rate) for hz in (1000, 6000, 18100))

    def powers(wave):
        blocks = torch.where(frame_mask[..., None], wave.unflatten(1, (-1, hop)), 0.)
        spec = torch.fft.rfft(blocks * window).abs().square() / hop**2
        return torch.stack((blocks.square().mean(-1), spec[..., mid:top].sum(-1),
                            spec[..., low:mid].sum(-1)), -1)

    x, y = powers(predicted), powers(target)
    # 自然对数幅度差，约 2.17 dB 内用平滑二次区间。功率底限避免静音处无穷大。
    error = .5 * (torch.log(x + 1.e-8) - torch.log(y + 1.e-8))
    heard = frame_mask & (y[..., 0] > 1.e-6)
    known = heard[..., None] & (y > 1.e-8)

    def robust(z, mask):
        penalty = F.smooth_l1_loss(z, torch.zeros_like(z), beta=.25, reduction='none')
        return weighted_mean(penalty, mask)

    level = robust(error[..., 0], heard)
    spectrum = robust(error[..., 1:], known[..., 1:])
    change = robust(error.diff(dim=1), known[:, 1:] & known[:, :-1])
    quiet = robust(error[..., 0].relu(), frame_mask & ~heard)
    return level + .5 * spectrum + .3 * change + .20 * quiet


def waveform_objectives(predicted,target,f0,voiced,frame_mask,*,sample_rate=44100,hop=512):
    if predicted.shape!=target.shape or predicted.shape[-1]!=frame_mask.shape[1]*hop:
        raise ValueError('波形、目标及有效帧时轴必须完全等长')
    # 两侧原始波形均先通过校验，之后才允许任何 _clean_audio。否则总入口的
    # 清洗会把有效区 NaN/Inf 伪装成有限零值，直接调用与包装调用的行为不同。
    _harmonic_context(predicted, f0, voiced, frame_mask, sample_rate, hop)
    _harmonic_context(target, f0, voiced, frame_mask, sample_rate, hop, is_target=True)
    sample_mask=frame_mask.repeat_interleave(hop,1)
    harmonic_predicted, harmonic_target = _paired_audio(predicted, target)
    predicted = _clean_audio(harmonic_predicted, sample_mask)
    target = _clean_audio(harmonic_target, sample_mask)
    p,y=macro_envelopes(predicted,hop//4),macro_envelopes(target,hop//4)
    visible=frame_mask.repeat_interleave(4,1)
    macro=weighted_mean((p-y).abs(),visible)
    derivative=weighted_mean(((p[:,1:]-p[:,:-1])-(y[:,1:]-y[:,:-1])).abs(),visible[:,1:]&visible[:,:-1])
    hf_mod = _hf_modulation_loss(harmonic_predicted, harmonic_target, f0, voiced, frame_mask, sample_rate, hop)
    tilt, valley = _spectral_pair_losses(harmonic_predicted, harmonic_target, f0, voiced, frame_mask, sample_rate, hop)
    return {'wave_stft':multiresolution_stft(predicted,target,sample_mask),
        'wave_valley':valley,
        'wave_macro':macro,'wave_macro_delta':derivative,'wave_hf_mod':hf_mod,
        'lf_cycle_coherence':lf_cycle_coherence_loss(harmonic_predicted,harmonic_target,f0,voiced,frame_mask,
            sample_rate=sample_rate,hop=hop), 'glottal_tilt':tilt}
