"""本地 RMVPE 的严格加载及 F0/清浊观察，不依赖训练框架和其他提取器。"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from utils.audio import reflect_pad_1d, resample_audio
from .constants import MEL_FMAX, MEL_FMIN, N_MELS, SAMPLE_RATE, WINDOW_LENGTH
from .model import E2E0
from .spec import MelSpectrogram
from .utils import align_f0_to_frames, to_local_average_f0, to_viterbi_f0


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} 必须为正整数，收到 {value!r}")
    return int(value)


@torch.no_grad()
def prepare_rmvpe_mel(audio, sample_rate, mel_extractor, *, device='cpu', hop_length=160):
    """PT与ONNX共用原发布前端，禁止各自重采样或用不同STFT边界后再比较。

    centered-STFT会多出一帧，所以零填充后的采样数必须为32*hop的整数倍减hop，
    而非简单补齐到32*hop。这里只复用现有resample_audio/MelSpectrogram，
    不改变滤波器、幅度谱、HTK/Slaney定义、阈值或音频增益。
    """
    sample_rate = _positive_integer(sample_rate, 'sample_rate')
    if _positive_integer(hop_length, 'hop_length') != 160:
        raise ValueError('RMVPE发布模型只支持16kHz/hop160')
    waveform = resample_audio(np.asarray(audio), sample_rate, SAMPLE_RATE)
    if waveform.size == 0:
        raise ValueError('RMVPE不接受空音频')
    n_frames = len(waveform) // hop_length + 1
    segment = 32 * hop_length
    padded_samples = ((len(waveform) + hop_length + segment - 1) // segment) * segment - hop_length
    values = torch.from_numpy(waveform).unsqueeze(0).to(device)
    values = F.pad(values, (0, padded_samples - len(waveform)))
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        mel = mel_extractor(values, center=True)
    if mel.shape[-1] % 32 or mel.shape[-1] < n_frames:
        raise RuntimeError('RMVPE中心帧与32倍数padding不一致')
    return mel, n_frames


class RMVPE:
    """只产生音高 Hz 与清浊观察；不推断声区、气息、声门或其他声乐标签。

    默认 CPU。没有模块级模型实例、自动 CUDA 选择或依赖缺失时的算法替换；
    显式构造且权重通过严格校验后，才移动到调用方指定的设备。
    """

    def __init__(self, model_path, hop_length=160, *, device="cpu"):
        if _positive_integer(hop_length, "hop_length") != 160:
            raise ValueError("本地 RMVPE 权重要求 16 kHz / hop160 的 10 ms 观察时间轴")
        path = Path(model_path)
        if path.is_dir():
            path = path / "model.pt"
        if not path.is_file():
            raise FileNotFoundError(f"RMVPE 权重不存在：{path}")
        target_device = torch.device("cpu" if device is None else device)
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as error:
            raise RuntimeError(f"RMVPE 无法以 weights_only=True 加载 {path}：{error}") from error
        if not isinstance(checkpoint, Mapping):
            raise ValueError("RMVPE checkpoint 必须为 state_dict 或包含 model 的字典")
        # 只支持已知的两种发布格式；不剥离未知前缀，也不 strict=False 丢弃层。
        state = checkpoint["model"] if "model" in checkpoint else checkpoint
        if not isinstance(state, Mapping) or not state:
            raise ValueError("RMVPE model 必须为非空 state_dict")
        for key, tensor in state.items():
            if not isinstance(key, str) or not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                raise ValueError("RMVPE state_dict 只能包含字符串键和稠密张量")
            if tensor.is_complex() or not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"RMVPE 权重包含复数、NaN 或 Inf：{key}")
        # 网络结构固定对应本地 model.pt，BatchNorm 的统计量也必须完整匹配。
        # 显式 CPU 构造，不受调用方全局默认设备或浮点类型影响。
        with torch.device("cpu"):
            model = E2E0(4, 1, (2, 2)).float()
        expected_state = model.state_dict()
        for key, tensor in state.items():
            # 拒绝加载时静默转换权重或 BatchNorm 统计量的数据类型。
            if key in expected_state and tensor.dtype != expected_state[key].dtype:
                raise ValueError(f"RMVPE 权重类型不匹配：{key}={tensor.dtype}，要求 {expected_state[key].dtype}")
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise RuntimeError(f"RMVPE 权重结构不匹配：{path}；{error}") from error
        self.model = model.eval().requires_grad_(False).to(device=target_device, dtype=torch.float32)
        self.hop_length = hop_length
        self.seg_length = 32 * hop_length
        self.checkpoint = path
        self.mel_extractor = MelSpectrogram(
            N_MELS, SAMPLE_RATE, WINDOW_LENGTH, hop_length, None, MEL_FMIN, MEL_FMAX,
        ).eval().to(target_device)

    @property
    def device(self):
        return next(self.model.parameters()).device

    @torch.no_grad()
    def mel2hidden(self, mel):
        if not isinstance(mel, torch.Tensor) or mel.ndim != 3 or mel.shape[1] != N_MELS:
            raise ValueError(f"RMVPE mel 必须为 [B,{N_MELS},T]")
        n_frames = mel.shape[-1]
        if mel.shape[0] == 0 or n_frames == 0:
            raise ValueError("RMVPE mel 的 batch 和时间轴不能为空")
        if mel.device != self.device or not mel.is_floating_point() or not bool(torch.isfinite(mel).all()):
            raise ValueError("RMVPE mel 的设备或浮点数值无效")
        # U-Net 的五次下采样要求时间长度为 32 的倍数。短序列允许重复反射，
        # 避免原实现在 reflect padding 大于输入帧数时直接崩溃。
        padding = (-n_frames) % 32
        mel = reflect_pad_1d(mel, 0, padding)
        return self.model(mel.float())[:, :n_frames]

    def decode(self, hidden, thred=0.03, use_viterbi=False):
        return (to_viterbi_f0 if use_viterbi else to_local_average_f0)(hidden, thred=thred)

    @torch.no_grad()
    def infer_from_audio(self, audio, sample_rate=16000, thred=0.03, use_viterbi=False):
        sample_rate = _positive_integer(sample_rate, "sample_rate")
        if isinstance(thred, bool) or not isinstance(thred, Real) or not isfinite(thred) or not 0 <= thred <= 1:
            raise ValueError("RMVPE 清浊阈值必须位于 [0,1]")
        mel, n_frames = prepare_rmvpe_mel(audio, sample_rate, self.mel_extractor,
                                         device=self.device, hop_length=self.hop_length)
        hidden = self.mel2hidden(mel)
        return self.decode(hidden[:, :n_frames], thred=thred, use_viterbi=use_viterbi)

    def get_pitch(
        self, waveform, samplerate, length, *, hop_size,
        f0_min=65, f0_max=1100, speed=1, interp_uv=False,
    ):
        """兼容旧调用方；默认返回清音为 0 的 F0 和 True 表示清音的 uv。

        f0_min/f0_max 保留为旧接口参数，和原 RMVPE 路径一致，不据此裁剪模型
        的合法观察。新 API 从不启用 interp_uv，以免混淆观察和补全曲线。
        """
        samplerate = _positive_integer(samplerate, "samplerate")
        hop_size = _positive_integer(hop_size, "hop_size")
        if isinstance(length, bool) or not isinstance(length, Integral) or length < 0:
            raise ValueError("length 必须为非负整数")
        if isinstance(speed, bool) or not isinstance(speed, Real) or not isfinite(speed) or speed <= 0:
            raise ValueError("speed 必须为正有限值")
        target_hop = int(np.round(hop_size * speed))
        if target_hop <= 0:
            raise ValueError("变速后的 hop_size 必须为正整数")
        if length == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.bool_)
        observations = self.infer_from_audio(waveform, sample_rate=samplerate)
        f0 = align_f0_to_frames(observations, self.hop_length / SAMPLE_RATE, target_hop / samplerate, length)
        uv = f0 == 0
        if interp_uv and np.any(~uv):
            indices = np.arange(len(f0))
            f0 = np.interp(indices, indices[~uv], f0[~uv]).astype(np.float32)
        return f0, uv
