"""G.7 整曲标量响度对齐：测量支路和输出支路严格分离。

ITU-R BS.1770-5 Annex 1：K加权、400ms完整块、75%重叠、-70/-10双门限；
Annex 2：4倍多相插值仅估计dBTP，不宣称连续时间精确峰值或认证仪表。
官方48kHz二阶系数参见Annex 1表1/2。其它采样率按等响应双线性变换生成，
低于8kHz的测试/输入仅在测量副本上重采样到48kHz。输出始终是原波形乘
唯一正标量，不使用滤波输出，不做单片归一、动态压缩、限幅或削波。
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

LOUDNESS_DEFAULTS = {
    "loudness_norm_enabled": True, "target_lufs": -19.,
    "peak_ceiling_dbfs": -1., "max_gain_db": 18.,
}
LOUDNESS_FIELDS = (
    "measured_lufs", "applied_gain_db", "true_peak_dbfs_before", "true_peak_dbfs_after",
)
LOUDNESS_METHOD = "itu_bs1770_gated_mono_k_400ms_75pct_v1"
TRUE_PEAK_METHOD = "4x_polyphase_kaiser_8.6_estimate"


def loudness_options(config=None):
    """只接受四个响度字段；严格bool和有限数值，禁止字符串或bool冒充浮点。"""
    config = {} if config is None else config
    if not isinstance(config, Mapping) or set(config) - LOUDNESS_DEFAULTS.keys():
        raise ValueError("响度配置必须是四个公开参数组成的映射")
    result = {**LOUDNESS_DEFAULTS, **config}
    if type(result["loudness_norm_enabled"]) is not bool:
        raise ValueError("loudness_norm_enabled 必须为严格布尔值")
    for key in ("target_lufs", "peak_ceiling_dbfs", "max_gain_db"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(key + " 必须为有限数值")
    if result["target_lufs"] >= 0 or result["peak_ceiling_dbfs"] > 0 or result["max_gain_db"] < 0:
        raise ValueError("target_lufs 必须小于0，peak_ceiling_dbfs 不大于0，max_gain_db 非负")
    return result


def _sample_rate(sr):
    if isinstance(sr, (bool, np.bool_)) or not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError("响度测量采样率必须为正整数")
    return int(sr)


def _mono(audio):
    raw = np.asarray(audio)
    if np.iscomplexobj(raw) or raw.dtype.kind not in "fiu":
        raise ValueError("响度测量只接受实数单声道采样")
    wave = np.asarray(raw, dtype=np.float64)
    if wave.ndim != 1 or not np.isfinite(wave).all():
        raise ValueError("响度测量只接受有限的单声道采样")
    return wave


def k_weighting_sos(sr):
    """返回[shelf, RLB]两个双二阶节，48kHz与ITU表1/2独立系数表数值相符。

    频率/Q/增益常数是48kHz官方数字传递函数的等响应参数化；
    RLB分子固定[1,-2,1]，不能套用普通Butterworth高通再归一化增益。
    此函数只用于测量副本，任何滤波采样均不会成为训练输出波形。
    """
    sr = _sample_rate(sr)
    if sr < 8000:
        raise ValueError("直接K滤波系数要求采样率至少8kHz；低采样率请走测量入口")
    k = math.tan(math.pi * 1681.974450955533 / sr)
    q, vh = .7071752369554196, 10 ** (3.999843853973347 / 20.)
    vb = vh ** .4996667741545416
    a0 = 1. + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0,
             (vh - vb * k / q + k * k) / a0, 1.,
             2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    k, q = math.tan(math.pi * 38.13547087602444 / sr), .5003270373238773
    a0 = 1. + k / q + k * k
    rlb = [1., -2., 1., 1., 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    return np.asarray([shelf, rlb], dtype=np.float64)


def measure_gated_lufs(audio, sr):
    """单声道有声门控积分LUFS；无完整块/无有效能量时返回None供JSON写null。

    只统计完整400ms块，100ms步进（75%重叠），严格丢弃尾部不完整块；
    相对阈值由绝对门控后的线性能量平均求得，不平均dB、不循环迭代阈值。
    """
    from scipy.signal import resample_poly, sosfilt
    sr, wave = _sample_rate(sr), _mono(audio)
    if not len(wave) or len(wave) < math.ceil(.4 * sr):
        return None
    if sr < 8000:
        divisor = math.gcd(sr, 48000)
        wave = resample_poly(wave, 48000 // divisor, sr // divisor)
        sr = 48000
    filtered = sosfilt(k_weighting_sos(sr), wave)
    block, step = round(.4 * sr), max(1, round(.1 * sr))
    if len(filtered) < block:
        return None
    # 前缀和避免整曲每个重叠窗都复制一遍；能量统计始终在float64进行。
    power = np.square(filtered)
    prefix = np.concatenate(([0.], np.cumsum(power, dtype=np.float64)))
    starts = np.arange(0, len(filtered) - block + 1, step, dtype=np.int64)
    energies = np.maximum(0., (prefix[starts + block] - prefix[starts]) / block)
    if not np.isfinite(energies).all():
        raise ValueError("K加权能量溢出，拒绝无效录音")
    absolute_power = 10 ** ((-70. + .691) / 10.)
    absolute = energies[energies > absolute_power]
    if not len(absolute):
        return None
    relative_power = float(np.mean(absolute)) / 10.
    gated = energies[(energies > absolute_power) & (energies > relative_power)]
    if not len(gated):
        return None
    return float(-.691 + 10. * math.log10(float(np.mean(gated))))


def true_peak_dbfs(audio):
    """返回4倍多相过采样估计dBTP；全零或空信号返回None。

    浮点计算无需Annex2定点实现的-12dB预衰减。只在测量支路插值，
    输出音频保持原采样率；Kaiser FIR与两侧零延拓使边缘峰值也纳入估计。
    """
    from scipy.signal import resample_poly
    wave = _mono(audio)
    if not len(wave):
        return None
    # 短保护边消除resample_poly裁掉首尾FIR响应导致的峰值遗漏。
    padded = np.pad(wave, (32, 32))
    oversampled = resample_poly(padded, 4, 1, window=("kaiser", 8.6), padtype="constant")
    peak = max(float(np.max(np.abs(oversampled))), float(np.max(np.abs(wave))))
    if not math.isfinite(peak):
        raise ValueError("真峰值估计溢出，拒绝无效录音")
    return None if peak == 0 else float(20. * math.log10(peak))


def normalize_recording(audio, sr, options=None):
    """整曲测量后仅乘一次正标量，返回(原采样率浮点波形, 审计字典)。

    options只含四个响度字段。增益先限制到±max_gain_db，再受真峰值静态
    上限约束。若原输入高到不能同时满足衰减下限与峰值上限，显式拒绝，
    不擅自越过增益预算或局部削峰。无门控块或低于-55LUFS一律保持0dB。
    """
    sr, wave = _sample_rate(sr), _mono(audio)
    o = loudness_options(options)
    measured, before = measure_gated_lufs(wave, sr), true_peak_dbfs(wave)
    gain_db, reason = 0., "disabled"
    if o["loudness_norm_enabled"]:
        if measured is None:
            reason = "no_gated_blocks"
        elif measured < -55.:
            reason = "below_minus55_lufs"
        else:
            gain_db = min(o["max_gain_db"], max(-o["max_gain_db"], o["target_lufs"] - measured))
            if before is not None:
                limit = o["peak_ceiling_dbfs"] - before
                if limit < -o["max_gain_db"] - 1e-9:
                    raise ValueError("loudness_gain_bounds_conflict: 原录音真峰值无法在增益预算内降至上限")
                gain_db = min(gain_db, limit)
            reason = "normalized"
    scalar = 10. ** (gain_db / 20.)
    if not math.isfinite(scalar) or scalar <= 0:
        raise ValueError("整曲增益无法表示为有限正标量")
    dtype = np.float32 if np.asarray(audio).dtype == np.float32 else np.float64
    output = np.asarray(wave * scalar, dtype=dtype)
    after = true_peak_dbfs(output)
    # FLOAT舍入可能使测量峰值高出最后几个ULP。仅整体回退一次极小标量，
    # 不改动单个采样、不做clip，并在±预算不能兼容时明确阻断。
    if reason == "normalized" and after is not None and after > o["peak_ceiling_dbfs"]:
        adjusted = gain_db + o["peak_ceiling_dbfs"] - after - 1e-6
        if adjusted < -o["max_gain_db"] - 1e-9:
            raise ValueError("loudness_gain_bounds_conflict: 浮点保护余量超出增益预算")
        gain_db, scalar = adjusted, 10. ** (adjusted / 20.)
        output = np.asarray(wave * scalar, dtype=dtype)
        after = true_peak_dbfs(output)
    if not np.isfinite(output).all():
        raise ValueError("整曲标量增益输出溢出")
    return output, {
        "measured_lufs": measured, "applied_gain_db": float(gain_db),
        "true_peak_dbfs_before": before, "true_peak_dbfs_after": after,
        "loudness_method": LOUDNESS_METHOD, "true_peak_method": TRUE_PEAK_METHOD,
        "loudness_reason": reason, "loudness_options": o,
    }
