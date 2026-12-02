"""预处理阶段的 RMVPE 音高观察 API；本模块导入时不创建模型或初始化 GPU。"""

from __future__ import annotations

from numbers import Integral
from pathlib import Path

import numpy as np


class RMVPEPitch:
    """本地 RMVPE 包装：输出 Hz，清音保持为 0，绝不冒充声乐语义标注。"""

    def __init__(self, checkpoint: str | Path, device="cpu"):
        # 延迟导入与显式构造，避免配置检查或工具导入时加载数百 MB 的权重。
        from modules.pe.rmvpe.inference import RMVPE
        if device == 'auto':
            import torch
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.extractor = RMVPE(checkpoint, device=device)
        self.checkpoint = self.extractor.checkpoint

    @property
    def model(self):
        """便于调用方核验冻结状态；不额外复制一份模型。"""
        return self.extractor.model

    @property
    def device(self):
        return self.extractor.device

    def extract(self, waveform: np.ndarray, sample_rate: int, n_frames: int, hop_size: int) -> np.ndarray:
        """[S] 单声道浮点音频 -> [n_frames] float32 F0；按秒时间戳对齐。

        清浊状态来源于 RMVPE 的置信阈值，不能据此产生 registration、onset、
        breathiness 等声乐训练标签。此接口不接收也不混合多声道。
        """
        for value, name in ((sample_rate, "sample_rate"), (hop_size, "hop_size")):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} 必须为正整数")
        if isinstance(n_frames, bool) or not isinstance(n_frames, Integral) or n_frames < 0:
            raise ValueError("n_frames 必须为非负整数")
        values = np.asarray(waveform)
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.floating):
            raise ValueError("RMVPEPitch 输入必须为一维浮点单声道音频")
        if not np.isfinite(values).all():
            raise ValueError("RMVPEPitch 输入包含 NaN 或 Inf")
        if n_frames == 0:
            return np.empty(0, dtype=np.float32)
        if values.size == 0:
            raise ValueError("非空目标帧不能从空音频提取 F0")
        f0, _ = self.extractor.get_pitch(
            values, sample_rate, n_frames, hop_size=hop_size, interp_uv=False,
        )
        if f0.shape != (n_frames,) or f0.dtype != np.float32 or not np.isfinite(f0).all():
            raise RuntimeError("RMVPE 返回了错误形状、类型或非有限 F0")
        return np.ascontiguousarray(f0)
