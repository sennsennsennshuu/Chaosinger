"""v3 自包含 VR 推理及 HF4 双轨功率；不生成任何替代谐噪标签。

真实模型只在 separate 首次调用时加载。doctor 和缓存绑定使用只读检查接口，
仅计算文件 SHA256、核验交付配置，不分配网络、更不申请 GPU 显存。
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
from pathlib import Path
import threading
from typing import Protocol

import numpy as np
import yaml

from basics.config import PROJECT_ROOT, project_path
from preprocessing.v3_contract import HF_BANDS_HZ, positive_int

DEFAULT_CHECKPOINT = 'checkpoints/vr/model.pt'
VR_SAMPLE_RATE = 44100
VR_FFT_SIZE = 2048
VR_HOP_SIZE = 512
VR_CONFIG = {'sr': VR_SAMPLE_RATE, 'n_fft': VR_FFT_SIZE, 'hop_length': VR_HOP_SIZE,
             'n_out': 32, 'n_out_lstm': 128, 'is_mono': True}


class Separator(Protocol):
    """生产实例与显式测试替身共用的最小接口；返回两条原长单声道波形。"""

    def separate(self, waveform: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
        ...


def _sha(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _identity(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def read_vr_config(path: Path) -> dict:
    """严格核验已有模型的唯一前端和网络尺寸，不猜测缺项或替换配置。"""
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(config, dict) or set(config) != set(VR_CONFIG):
        raise ValueError('VR config.yaml 必须完整声明交付的六项规格')
    for name, expected in VR_CONFIG.items():
        if type(config[name]) is not type(expected) or config[name] != expected:
            raise ValueError(f'VR 配置 {name} 必须为 {expected!r}，实际为 {config[name]!r}')
    return dict(config)


def source_files() -> dict[str, str]:
    """绑定实际执行的迁入代码及许可；不包含环境目录或旧工程路径。"""
    paths = [PROJECT_ROOT / 'modules/hnsep/__init__.py', Path(__file__),
             *(PROJECT_ROOT / 'modules/hnsep/vr').glob('*.py'),
             PROJECT_ROOT / 'modules/hnsep/vr/LICENSE', PROJECT_ROOT / 'modules/hnsep/vr/NOTICE']
    return {path.relative_to(PROJECT_ROOT).as_posix(): _sha(path) for path in sorted(paths)}


def inspect_vr_checkpoint(checkpoint: str | Path = DEFAULT_CHECKPOINT) -> dict:
    """只读检查模型与相邻配置的存在、规格和 SHA；绝不调用 torch.load。"""
    model = project_path(checkpoint)
    config_path = model.with_name('config.yaml')
    for path in (model, config_path):
        if not path.resolve().is_relative_to(PROJECT_ROOT):
            raise ValueError('VR 模型与配置必须是当前项目内的真实交付文件')
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'VR 缺少非空交付文件：{path.relative_to(PROJECT_ROOT)}')
    before = {path: _identity(path) for path in (model, config_path)}
    config = read_vr_config(config_path)
    files = {role: {'path': path.relative_to(PROJECT_ROOT).as_posix(),
                    'sha256': _sha(path), 'size_bytes': path.stat().st_size}
             for role, path in (('checkpoint', model), ('config', config_path))}
    if any(_identity(path) != stamp for path, stamp in before.items()):
        raise RuntimeError('VR 文件在只读核验时发生变化，请等待文件交付完成后重试')
    return {'format': 'chaosinger.v3.vr.v1', 'config': config, 'files': files,
            'source_sha256': source_files(), 'output': 'harmonic_then_wave_minus_harmonic',
            'hf_fft': VR_FFT_SIZE, 'hf_window': 'numpy_hanning_symmetric',
            'hf_power': 'onesided_parseval_sum_div_nfft_window_square_sum',
            'frame_origin': 'center_at_sample_0', 'hf_bands_hz': [list(b) for b in HF_BANDS_HZ]}


def _wave(waveform, name: str) -> np.ndarray:
    values = np.asarray(waveform)
    if (values.ndim != 1 or not values.size or values.dtype.kind != 'f'
            or not np.isfinite(values).all()):
        raise ValueError(f'{name} 必须是非空、有限的一维浮点单声道波形')
    with np.errstate(over='ignore'):
        result = np.ascontiguousarray(values, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f'{name} 超出 float32 有限范围')
    return result


class VRSeparator:
    """冻结 CascadedNet 的原长双轨接口；模型不匹配或设备不可用立即报错。"""

    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str = 'cpu'):
        if not isinstance(device, str) or (device not in ('cpu', 'cuda', 'auto')
                and not (device.startswith('cuda:') and device[5:].isdigit())):
            raise ValueError('VR device 必须为 cpu、cuda、cuda:<编号> 或 auto')
        self.checkpoint = project_path(checkpoint)
        self.requested_device = device
        self._files = (self.checkpoint, self.checkpoint.with_name('config.yaml'))
        if any(not path.resolve().is_relative_to(PROJECT_ROOT) for path in self._files):
            raise ValueError('VR 模型与配置必须位于当前项目内')
        # 在计算 SHA 之前冻结身份；不能把核验后瞬间替换的新文件误绑到旧 SHA。
        self._stamps = tuple(_identity(path) for path in self._files)
        self._binding = inspect_vr_checkpoint(checkpoint)
        self._check_files()
        self._model = None
        self._lock = threading.RLock()

    @property
    def binding(self) -> dict:
        """返回可独立序列化的快照，外部修改不能污染真实模型身份。"""
        return deepcopy(self._binding)

    def _check_files(self):
        if tuple(_identity(path) for path in self._files) != self._stamps:
            raise RuntimeError('VR 权重或配置已变化；必须重新创建分离器并重建缓存绑定')

    def separate(self, waveform, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
        """predict_from_audio 输出谐波；非周期轨严格等于原波减去谐波。

        不归一化录音、不猜测声道、不改变长度；采样率转换由既有公共前端完成。
        推理串行锁同时保护惰性加载和同一实例，避免多线程重复占用模型资源。
        """
        sr = positive_int(sample_rate, 'sample_rate')
        if sr != VR_SAMPLE_RATE:
            raise ValueError('真实 VR 只接受 44100 Hz；请先通过公共前端重采样并保留原采样率')
        wave = _wave(waveform, 'VR 输入')
        import torch
        from modules.hnsep.vr import load_sep_model

        with self._lock:
            self._check_files()
            if self._model is None:
                device = ('cuda' if torch.cuda.is_available() else 'cpu') if self.requested_device == 'auto' else self.requested_device
                if device.startswith('cuda') and not torch.cuda.is_available():
                    raise RuntimeError('显式请求的 VR CUDA 不可用，禁止静默回退 CPU')
                self._model = load_sep_model(self.checkpoint, device=device)
                self._check_files()
            device = next(self._model.parameters()).device
            # 拷贝只读数组，防止 torch.from_numpy 对不可写输入发出未定义行为警告。
            audio = torch.from_numpy(wave.copy()).to(device=device).reshape(1, 1, -1)
            with torch.inference_mode():
                output = self._model.predict_from_audio(audio)
            if output.shape != audio.shape or not torch.isfinite(output).all():
                raise RuntimeError('VR 返回错误长度／维度或非有限谐波，不能生成监督缓存')
            harmonic = output[0, 0].float().cpu().numpy().copy()
            self._check_files()
        aperiodic = np.ascontiguousarray(wave - harmonic, dtype=np.float32)
        if not np.isfinite(aperiodic).all():
            raise RuntimeError('VR 差值非周期轨非有限')
        return harmonic, aperiodic


@lru_cache(maxsize=1)
def get_vr_separator() -> VRSeparator:
    """未显式注入的公共 API 使用项目真实 VR；没有伪标签或算法回退。"""
    return VRSeparator()


def _signal_frames(wave, sample_rate: int, hop_size: int) -> np.ndarray:
    """独立调用 HF API 时也采用 waveform_features 相同的 40ms / -65dBFS 门控。"""
    centers = np.arange(len(wave) // hop_size) * hop_size
    width = max(hop_size, round(.04 * sample_rate))
    left = np.maximum(0, centers - width // 2)
    right = np.minimum(len(wave), centers + (width + 1) // 2)
    prefix = np.r_[0., np.cumsum(wave.astype(np.float64) ** 2)]
    power = np.maximum(0., prefix[right] - prefix[left]) / np.maximum(1, right - left)
    return power >= 10 ** (-65 / 10)


def hf_band_features(harmonic, aperiodic, sample_rate: int, *, hop_size: int = VR_HOP_SIZE,
        source_sample_rate: int | None = None, source_bandlimit_hz: float | None = None,
        signal_mask=None) -> dict[str, np.ndarray]:
    """计算 [T,8] 双轨 HF4 dBFS 和独立门控；四谐波列在前、四非周期列在后。

    居中采样点零、2048 对称 Hann、常数零补边；单边谱内部 bin 乘二，
    再除以 n_fft * sum(window**2)，得到频带内真实均方功率。绝不能把
    原始 FFT 平方或平均 bin 能量当 dBFS，否则满幅正弦会改变标签零点。
    """
    sr, hop = positive_int(sample_rate, 'sample_rate'), positive_int(hop_size, 'hop_size')
    harmonic, aperiodic = _wave(harmonic, 'harmonic'), _wave(aperiodic, 'aperiodic')
    if harmonic.shape != aperiodic.shape:
        raise ValueError('VR 两轨必须与原录音等长')
    frames = len(harmonic) // hop
    if not frames:
        raise ValueError('VR 高频提取至少需要一个真实完整 hop')
    source_rate = sr if source_sample_rate is None else positive_int(source_sample_rate, 'source_sample_rate')
    bandlimit = min(sr, source_rate) / 2
    if source_bandlimit_hz is not None:
        if (isinstance(source_bandlimit_hz, (bool, np.bool_)) or not np.isfinite(source_bandlimit_hz)
                or source_bandlimit_hz <= 0):
            raise ValueError('source_bandlimit_hz 必须为正有限值')
        bandlimit = min(bandlimit, source_bandlimit_hz)
    if signal_mask is None:
        signal = _signal_frames(harmonic.astype(np.float64) + aperiodic, sr, hop)
    else:
        signal = np.asarray(signal_mask)
        if signal.shape != (frames,) or signal.dtype != np.bool_:
            raise ValueError('signal_mask 必须是与原长网格一致的 bool [T]')
    freq = np.fft.rfftfreq(VR_FFT_SIZE, d=1 / sr)
    bands = [(freq >= low) & (freq < upper) for low, upper in HF_BANDS_HZ]
    available = np.array([upper <= bandlimit and band.any()
                          for (_, upper), band in zip(HF_BANDS_HZ, bands)], dtype=bool)
    mask = signal[:, None] & np.tile(available, 2)[None]
    values = np.full((frames, 8), -120., dtype=np.float32)
    centers = np.arange(frames) * hop
    window = np.hanning(VR_FFT_SIZE)
    weights = np.full(VR_FFT_SIZE // 2 + 1, 2., dtype=np.float64)
    weights[[0, -1]] = 1.
    weights /= VR_FFT_SIZE * np.sum(window ** 2)
    for track, wave in enumerate((harmonic, aperiodic)):
        padded = np.pad(wave.astype(np.float64), (VR_FFT_SIZE // 2, VR_FFT_SIZE // 2))
        windows = np.lib.stride_tricks.sliding_window_view(padded, VR_FFT_SIZE)
        # 固定小批次限制 CPU 临时内存；长句不会构造完整 T*2048 复数矩阵。
        for start in range(0, frames, 256):
            stop = min(frames, start + 256)
            spectrum = np.fft.rfft(windows[centers[start:stop]] * window, axis=1)
            power = np.abs(spectrum) ** 2 * weights
            for band_index, band in enumerate(bands):
                if available[band_index]:
                    values[start:stop, track * 4 + band_index] = 10 * np.log10(
                        np.maximum(power[:, band].sum(axis=1), 1e-12))
    if not np.isfinite(values).all() or (values[mask] > 20.).any():
        raise ValueError('VR 高频功率超出固定 [-120,20] dBFS 合同，拒绝裁剪伪造真值')
    return {'values': np.where(mask, values, 0).astype(np.float32),
            'weights': mask.astype(np.float32), 'mask': mask}


def extract_vr_hf(waveform, sample_rate: int, *, vr_separator: Separator | None = None,
        hop_size: int = VR_HOP_SIZE, source_sample_rate: int | None = None,
        source_bandlimit_hz: float | None = None, signal_mask=None) -> dict[str, np.ndarray]:
    """显式注入真实分离器或测试替身，验证原长重构后才计算高频标签。"""
    wave = _wave(waveform, 'VR 输入')
    separator = get_vr_separator() if vr_separator is None else vr_separator
    if not callable(getattr(separator, 'separate', None)):
        raise TypeError('vr_separator 必须显式实现 separate(waveform, sample_rate) 双轨接口')
    tracks = separator.separate(wave, sample_rate)
    if not isinstance(tracks, (tuple, list)) or len(tracks) != 2:
        raise ValueError('VR 分离器必须返回 (harmonic, aperiodic) 两轨')
    harmonic, aperiodic = (_wave(track, 'VR 输出') for track in tracks)
    if (harmonic.shape != wave.shape or aperiodic.shape != wave.shape
            or not np.allclose(harmonic.astype(np.float64) + aperiodic, wave, rtol=2e-6, atol=2e-7)):
        raise ValueError('VR 两轨必须保持原长且 harmonic + aperiodic 必须重构原录音')
    return hf_band_features(harmonic, aperiodic, sample_rate, hop_size=hop_size,
        source_sample_rate=source_sample_rate, source_bandlimit_hz=source_bandlimit_hz,
        signal_mask=signal_mask)
