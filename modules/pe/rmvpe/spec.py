"""RMVPE 权重专用前端：HTK 刻度、Slaney 面积归一化和自然对数。"""

from __future__ import annotations

from math import isfinite

import numpy as np
import torch
import torch.nn.functional as F

from utils.audio import build_mel_basis, reflect_pad_1d


class MelSpectrogram(torch.nn.Module):
    """保持原 RMVPE 的频率定义，与 PC-NSF 的 Slaney 刻度前端分开使用。"""

    def __init__(
        self, n_mel_channels, sampling_rate, win_length, hop_length,
        n_fft=None, mel_fmin=0, mel_fmax=None, clamp=1e-5,
    ):
        super().__init__()
        n_fft = win_length if n_fft is None else n_fft
        mel_fmax = sampling_rate / 2 if mel_fmax is None else mel_fmax
        if any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in (win_length, hop_length, n_fft)):
            raise ValueError("RMVPE FFT、窗口和 hop 必须为正整数")
        if win_length > n_fft or not isfinite(clamp) or clamp <= 0:
            raise ValueError("RMVPE 要求 win_length <= n_fft 且 clamp 为正有限值")
        basis = build_mel_basis(
            sampling_rate, n_fft, n_mel_channels, mel_fmin, mel_fmax, htk=True,
        )
        self.register_buffer("mel_basis", torch.from_numpy(basis))
        self.register_buffer("window", torch.hann_window(win_length, periodic=True, device="cpu", dtype=torch.float32))
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.sampling_rate = sampling_rate
        self.n_mel_channels = n_mel_channels
        self.clamp = clamp

    def forward(self, audio, keyshift=0, speed=1, center=True):
        if not isinstance(audio, torch.Tensor) or audio.ndim != 2 or min(audio.shape) == 0:
            raise ValueError("RMVPE 音频必须为非空的 [B,S] 张量")
        if not audio.is_floating_point() or not bool(torch.isfinite(audio).all()):
            raise ValueError("RMVPE 音频必须为有限实数浮点值")
        if audio.device != self.mel_basis.device:
            raise ValueError("RMVPE 音频与 mel 前端必须位于同一设备")
        if not isfinite(keyshift) or not isfinite(speed) or speed <= 0:
            raise ValueError("RMVPE keyshift 必须有限，speed 必须为正有限值")
        factor = 2.0 ** (keyshift / 12.0)
        n_fft_new = int(np.round(self.n_fft * factor))
        win_length_new = int(np.round(self.win_length * factor))
        hop_length_new = int(np.round(self.hop_length * speed))
        if min(n_fft_new, win_length_new, hop_length_new) <= 0:
            raise ValueError("RMVPE 变速/变调后的 FFT、窗口或 hop 无效")
        with torch.autocast(device_type=audio.device.type, enabled=False):
            waveform = audio.float()
            window = self.window.float() if win_length_new == self.win_length else torch.hann_window(
                win_length_new, periodic=True, device=audio.device, dtype=torch.float32,
            )
            if center:
                # 与 torch.stft(center=True) 一致，但允许短音频反射超过一次。
                waveform = reflect_pad_1d(waveform, n_fft_new // 2, n_fft_new // 2)
            elif waveform.shape[-1] < n_fft_new:
                waveform = reflect_pad_1d(waveform, 0, n_fft_new - waveform.shape[-1])
            magnitude = torch.stft(
                waveform, n_fft=n_fft_new, hop_length=hop_length_new,
                win_length=win_length_new, window=window,
                center=False, normalized=False, onesided=True, return_complex=True,
            ).abs()
            if keyshift != 0:
                size = self.n_fft // 2 + 1
                if magnitude.shape[1] < size:
                    magnitude = F.pad(magnitude, (0, 0, 0, size - magnitude.shape[1]))
                magnitude = magnitude[:, :size] * self.win_length / win_length_new
            mel = self.mel_basis.float() @ magnitude
            result = torch.log(mel.clamp_min(self.clamp))
        if not bool(torch.isfinite(result).all()):
            raise RuntimeError("RMVPE mel 前端产生 NaN 或 Inf")
        return result
