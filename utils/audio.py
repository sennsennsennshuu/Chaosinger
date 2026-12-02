"""与本地 PC-NSF-HiFiGAN 权重配套的音频读入、重采样及 mel 特征。

这里的 mel 是幅度谱经过 Slaney 面积归一化滤波后取自然对数；不能把
功率谱、HTK 刻度或 log10 特征直接交给同一份声码器权重。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import gcd, isfinite
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from torch import nn


def _positive_int(value: Any, name: str) -> int:
    """排除 bool 和浮点近似值，防止错误配置被隐式取整。"""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} 必须为正整数，收到 {value!r}")
    return int(value)


@dataclass(frozen=True)
class AudioSpec:
    """统一音频规格；默认值逐项对应本地 2025.02 PC-NSF 配置。

    ``from_config(config['audio'])`` 和 ``AudioSpec(**config['audio'])``
    均可使用。配置与权重是否配套由 ``validate_vocoder_config`` 逐项检查，
    不以文件夹名称猜测实际规格。
    """

    sample_rate: int = 44100
    hop_size: int = 512
    n_fft: int = 2048
    win_size: int = 2048
    num_mels: int = 128
    fmin: float = 40.0
    fmax: float = 16000.0

    def __post_init__(self) -> None:
        for name in ("sample_rate", "hop_size", "n_fft", "win_size", "num_mels"):
            _positive_int(getattr(self, name), name)
        if self.hop_size > self.n_fft or self.win_size > self.n_fft:
            raise ValueError("hop_size 和 win_size 均不得大于 n_fft")
        for name in ("fmin", "fmax"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"{name} 必须为有限数值，收到 {value!r}")
        if not 0 <= self.fmin < self.fmax <= self.sample_rate / 2:
            raise ValueError("必须满足 0 <= fmin < fmax <= sample_rate / 2")

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | AudioSpec) -> AudioSpec:
        """读取 audio 小节；兼容声码器使用的 sampling_rate 名称并检查冲突。"""
        if isinstance(config, cls):
            return config
        if not isinstance(config, Mapping):
            raise TypeError("audio 配置必须为字典或 AudioSpec")
        values = dict(config)
        if "sampling_rate" in values:
            rate = values.pop("sampling_rate")
            if "sample_rate" in values and values["sample_rate"] != rate:
                raise ValueError("sample_rate 与 sampling_rate 配置冲突")
            values["sample_rate"] = rate
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"audio 配置包含未知字段：{sorted(unknown)}")
        return cls(**values)

    @property
    def sampling_rate(self) -> int:
        """只读别名，便于对照声码器 config.json。"""
        return self.sample_rate

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate_vocoder_config(self, config: Mapping[str, Any]) -> None:
        """规格字段必须存在且完全相同；不接受字符串数字或错误的 pc_aug。"""
        if not isinstance(config, Mapping):
            raise TypeError("声码器 config.json 的根节点必须为对象")
        mismatches = []
        for name, expected in self.to_dict().items():
            key = "sampling_rate" if name == "sample_rate" else name
            actual = config.get(key)
            numeric = isinstance(actual, Real) and not isinstance(actual, bool)
            if not numeric or not isfinite(actual) or actual != expected:
                mismatches.append(f"{key}: 权重配置={actual!r}，audio 配置={expected!r}")
            elif name not in ("fmin", "fmax") and not isinstance(actual, Integral):
                mismatches.append(f"{key}: 权重配置必须是整数，收到 {actual!r}")
        if config.get("pc_aug") is not True:
            mismatches.append(f"pc_aug 必须为 true，收到 {config.get('pc_aug')!r}")
        if mismatches:
            raise ValueError("音频规格与 PC-NSF 声码器不匹配：" + "；".join(mismatches))


def build_mel_basis(
    sample_rate: int,
    n_fft: int,
    num_mels: int,
    fmin: float,
    fmax: float,
    *,
    htk: bool = False,
) -> np.ndarray:
    """不依赖 librosa 的 mel 滤波器，返回 float32 的 [M, FFT//2+1]。

    PC-NSF 使用分段线性/对数的 Slaney 刻度（htk=False）。RMVPE 的原始
    前端使用 HTK 刻度（htk=True），但同样保留 Slaney 的三角形面积归一化。
    两种刻度不能因为都叫 mel 而互换。
    """
    sample_rate = _positive_int(sample_rate, "sample_rate")
    n_fft = _positive_int(n_fft, "n_fft")
    num_mels = _positive_int(num_mels, "num_mels")
    if not all(isinstance(x, Real) and not isinstance(x, bool) and isfinite(x) for x in (fmin, fmax)):
        raise ValueError("mel 的频率边界必须为有限数值")
    if not 0 <= fmin < fmax <= sample_rate / 2:
        raise ValueError("mel 的频率边界必须满足 0 <= fmin < fmax <= Nyquist")

    def hz_to_mel(frequencies: np.ndarray) -> np.ndarray:
        frequencies = np.asarray(frequencies, dtype=np.float64)
        if htk:
            return 2595.0 * np.log10(1.0 + frequencies / 700.0)
        result = frequencies / (200.0 / 3)
        logarithmic = frequencies >= 1000.0
        result[logarithmic] = 15.0 + np.log(frequencies[logarithmic] / 1000.0) / (np.log(6.4) / 27.0)
        return result

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        if htk:
            return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
        result = mels * (200.0 / 3)
        logarithmic = mels >= 15.0
        result[logarithmic] = 1000.0 * np.exp((np.log(6.4) / 27.0) * (mels[logarithmic] - 15.0))
        return result

    low, high = hz_to_mel(np.array([fmin, fmax], dtype=np.float64))
    edges = mel_to_hz(np.linspace(low, high, num_mels + 2))
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    differences = np.diff(edges)
    ramps = edges[:, None] - frequencies[None, :]
    lower = -ramps[:-2] / differences[:-1, None]
    upper = ramps[2:] / differences[1:, None]
    # 先转 float32 再原位归一化，与配套前端的数值顺序一致。
    basis = np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)
    basis *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    if not np.isfinite(basis).all() or np.any(basis.max(axis=1) == 0):
        raise ValueError("mel 配置产生非有限值或空滤波器，请检查 FFT、mel 数量及频率边界")
    return np.ascontiguousarray(basis)


def reflect_pad_1d(waveform: torch.Tensor, left: int, right: int) -> torch.Tensor:
    """沿最后一维反射填充；短输入采用同一反射周期，避免 PyTorch 的长度限制。

    正常长度直接使用原生 reflect，因此不改变配套声码器的边界。只有一个
    样本时没有可反射的邻居，重复该唯一样本；空输入由上层按帧数单独处理。
    """
    if left < 0 or right < 0:
        raise ValueError("反射填充长度不能为负")
    length = waveform.shape[-1]
    if left == right == 0:
        return waveform
    if length == 0:
        raise ValueError("空音频无法执行反射填充")
    if length > max(left, right):
        return F.pad(waveform, (left, right), mode="reflect")
    if length == 1:
        return waveform.expand(*waveform.shape[:-1], left + 1 + right)
    period = 2 * (length - 1)
    indices = torch.arange(-left, length + right, device=waveform.device).remainder(period)
    indices = torch.minimum(indices, period - indices)
    return waveform.index_select(-1, indices)


def resample_audio(waveform: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """使用有抗混叠低通的有理多相重采样；不做增益归一化或声道混合。"""
    source_rate = _positive_int(source_rate, "source_rate")
    target_rate = _positive_int(target_rate, "target_rate")
    values = np.asarray(waveform)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.floating):
        raise ValueError("重采样输入必须为一维浮点单声道音频")
    if not np.isfinite(values).all():
        raise ValueError("音频包含 NaN 或 Inf")
    values = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("音频数值超出 float32 可表示范围")
    if values.size and source_rate != target_rate:
        divisor = gcd(source_rate, target_rate)
        values = resample_poly(values, target_rate // divisor, source_rate // divisor)
    if not np.isfinite(values).all():
        raise ValueError("重采样结果包含 NaN 或 Inf")
    return np.ascontiguousarray(values, dtype=np.float32)


def load_audio(path: str | Path, spec: AudioSpec, channel_policy: str = "reject") -> np.ndarray:
    """读为 float32 单声道；多声道默认报错，只有显式 mean 才作等权混音。"""
    if not isinstance(spec, AudioSpec):
        raise TypeError("spec 必须为 AudioSpec")
    if channel_policy not in ("reject", "mean"):
        raise ValueError("channel_policy 只允许 'reject' 或显式的 'mean'")
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"音频文件不存在：{audio_path}")
    waveform, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    if waveform.shape[0] == 0:
        raise ValueError(f"音频文件没有样本：{audio_path}")
    if waveform.shape[1] > 1:
        if channel_policy == "reject":
            raise ValueError(f"音频有 {waveform.shape[1]} 个声道：{audio_path}；确认需要混音后显式设置 channel_policy='mean'")
        # 用 float64 累加，避免多声道求和在 float32 内溢出；不调整混音响度。
        waveform = waveform.mean(axis=1, dtype=np.float64).astype(np.float32)
    else:
        waveform = waveform[:, 0]
    return resample_audio(waveform, rate, spec.sample_rate)


class MelSpectrogram(nn.Module):
    """PC-NSF 自然对数 mel：[B,S] -> [B,floor(S/hop),M]，保留输入梯度。"""

    def __init__(self, spec: AudioSpec):
        super().__init__()
        if not isinstance(spec, AudioSpec):
            raise TypeError("spec 必须为 AudioSpec")
        self.spec = spec
        self.register_buffer("mel_basis", torch.from_numpy(build_mel_basis(
            spec.sample_rate, spec.n_fft, spec.num_mels, spec.fmin, spec.fmax,
        )))
        self.register_buffer("window", torch.hann_window(spec.win_size, periodic=True, device="cpu", dtype=torch.float32))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if not isinstance(waveform, torch.Tensor) or waveform.ndim != 2:
            raise ValueError("waveform 必须为 [B,S] 张量，不能隐式合并 batch 或声道")
        if waveform.shape[0] == 0 or not waveform.is_floating_point():
            raise ValueError("waveform 必须有非空 batch，且使用实数浮点类型")
        if not bool(torch.isfinite(waveform).all()):
            raise ValueError("waveform 包含 NaN 或 Inf")
        if waveform.device != self.mel_basis.device:
            raise ValueError("waveform 与 MelSpectrogram 必须在同一设备，请显式移动模块")
        frames = waveform.shape[-1] // self.spec.hop_size
        if frames == 0:
            # 空帧结果仍连接输入计算图，且不会虚构短音频的首帧。
            return waveform.float()[:, :0, None].expand(-1, -1, self.spec.num_mels)
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            audio = waveform.float()
            padding = self.spec.n_fft - self.spec.hop_size
            audio = reflect_pad_1d(audio, padding // 2, (padding + 1) // 2)
            # n_fft-hop 的总填充配合 center=False，严格得到 floor(S/hop) 帧。
            spectrum = torch.stft(
                audio, n_fft=self.spec.n_fft, hop_length=self.spec.hop_size,
                win_length=self.spec.win_size, window=self.window.float(),
                center=False, normalized=False, onesided=True, return_complex=True,
            ).abs()
            mel = self.mel_basis.float() @ spectrum
            result = torch.log(mel.clamp_min(1e-5)).transpose(1, 2)
        if result.shape[1] != frames or not bool(torch.isfinite(result).all()):
            raise RuntimeError("mel 提取产生错误帧数或非有限值，拒绝继续处理")
        return result
