"""只负责自然对数 mel/F0 到波形的冻结 PC-NSF-HiFiGAN。"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from modules.nsf_hifigan.models import load_model
from utils.audio import AudioSpec


class _NumericCheckBatch:
    """保存设备上的标量判定；不保存音频或梯度图，退出时只收割一次。

    判定顺序保持原各工作集的调用顺序。任何失败都在外层 backward、
    梯度裁剪和 optimizer.step 之前抛出；失败不产生可提交的半步状态。
    """

    def __init__(self):
        self.pending = []
        self.check_count = 0
        self.host_collections = 0

    def add(self, condition, error_type, message):
        self.pending.append((condition.detach(), error_type, message))
        self.check_count += 1

    def finish(self):
        if not self.pending:
            return
        self.host_collections += 1
        conditions = torch.stack([entry[0] for entry in self.pending]).cpu().tolist()
        for passed, (_, error_type, message) in zip(conditions, self.pending, strict=True):
            if not passed:
                raise error_type(message)

    def clear(self):
        self.pending.clear()


class PCNSFHiFiGAN(nn.Module):
    """严格加载本地权重，保留 batch 和输入梯度，不生成任何声乐控制标签。"""

    def __init__(self, checkpoint: str | Path, spec: AudioSpec, device: str | torch.device = "cpu"):
        super().__init__()
        if not isinstance(spec, AudioSpec):
            raise TypeError("spec 必须为 AudioSpec")
        path = Path(checkpoint)
        if path.is_dir():
            path = path / "model.ckpt"
        # 加载器先在 CPU 逐项校验 config/state_dict，全部成功后才移动到指定设备。
        self.generator, self.config = load_model(path, audio_spec=spec)
        self.spec = spec
        self.checkpoint = path
        self.generator.to(device=torch.device(device), dtype=torch.float32)
        self.generator.requires_grad_(False)
        self.train(False)

    @property
    def device(self) -> torch.device:
        return next(self.generator.parameters()).device

    @property
    def model(self) -> nn.Module:
        """只读别名；不重复注册模块，避免 checkpoint 出现两套参数名称。"""
        return self.generator

    def train(self, mode: bool = True) -> PCNSFHiFiGAN:
        """父模型调用 train() 时，声码器仍保持冻结和 eval 状态。"""
        super().train(False)
        self.generator.requires_grad_(False)
        return self

    @contextmanager
    def defer_numeric_checks(self, *, source_only=False):
        """只为冻结声码器的 source_only 工作集显式聚合数值检查。

        普通 forward/forward_with_source 不进入此作用域时仍立即校验。
        形状、类型和设备检查始终即时；异常退出只清理，不覆盖原始异常。
        本作用域不接管 RNG，不删除 OOM 的保存/恢复约定。
        """
        if source_only is not True or any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError('汇总数值检查只允许冻结声码器的 source_only 训练')
        if getattr(self, '_numeric_check_batch', None) is not None:
            raise RuntimeError('同一声码器不能嵌套数值检查作用域')
        batch = _NumericCheckBatch()
        self._numeric_check_batch = batch
        try:
            yield batch
            batch.finish()
        finally:
            batch.clear()
            self._numeric_check_batch = None

    def _check_numeric(self, condition, error_type, message):
        """即时 API 与受控汇总共用同一判定，不删除任何有限值或范围约束。"""
        batch = getattr(self, '_numeric_check_batch', None)
        if batch is None:
            if not bool(condition):
                raise error_type(message)
        else:
            batch.add(condition, error_type, message)

    def _validate_inputs(self, mel: torch.Tensor, f0: torch.Tensor) -> None:
        """两条入口共用原 mel/F0 检查，保持错误条件和检查顺序一致。"""
        if not isinstance(mel, torch.Tensor) or mel.ndim != 3:
            raise ValueError("mel 必须为 [B,T,M] 张量")
        if not isinstance(f0, torch.Tensor) or f0.ndim != 2 or f0.shape != mel.shape[:2]:
            raise ValueError("f0 必须为 [B,T]，且 batch/帧数与 mel 完全一致")
        if mel.shape[0] == 0 or mel.shape[1] == 0 or mel.shape[2] != self.spec.num_mels:
            raise ValueError(f"mel 必须有非空 batch/时间轴，且末维为 {self.spec.num_mels}")
        if not mel.is_floating_point() or not f0.is_floating_point():
            raise TypeError("mel 和 f0 必须为实数浮点张量")
        if mel.device != self.device or f0.device != self.device:
            raise ValueError("mel、f0 与声码器必须位于同一设备，请在调用前显式移动")
        self._check_numeric(torch.isfinite(mel).all() & torch.isfinite(f0).all(),
                            ValueError, "mel/f0 包含 NaN 或 Inf")
        self._check_numeric(~(f0 < 0).any() & ~(f0 >= self.spec.sample_rate / 2).any(),
                            ValueError, "f0 必须为 [0, Nyquist) Hz；清音使用 0")

    def _validate_output(self, audio: torch.Tensor, mel: torch.Tensor) -> torch.Tensor:
        """共用原输出检查，并且只移除单通道维，保留 batch 边界。"""
        expected = (mel.shape[0], 1, mel.shape[1] * self.spec.hop_size)
        if tuple(audio.shape) != expected:
            raise RuntimeError(f"PC-NSF 输出形状错误：预期 {expected}，实际 {tuple(audio.shape)}")
        self._check_numeric(torch.isfinite(audio).all(), RuntimeError, "PC-NSF 输出包含 NaN 或 Inf")
        # 只移除单通道维，绝不 view(-1) 混合不同样本。
        return audio[:, 0, :]

    def forward(self, mel: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        self._validate_inputs(mel, f0)
        dtype = next(self.generator.parameters()).dtype
        # 不使用 no_grad：权重不求导，但训练时损失仍可经过声码器回传到 mel/F0。
        with torch.autocast(device_type=mel.device.type, enabled=False):
            audio = self.generator(mel.transpose(1, 2).to(dtype=dtype), f0.to(dtype=dtype))
        return self._validate_output(audio, mel)

    def forward_with_source(self, mel: torch.Tensor, f0: torch.Tensor,
                            source: torch.Tensor) -> torch.Tensor:
        """把外部激励送至原 MiniNSF 注入点，保持冻结权重和输入梯度。

        source 对应生成器的内部采样率，而不是最终音频采样率；长度必须
        严格为帧数乘实际 upp。只做可求导的精度转换，不分离计算图，
        让波形损失能够回传至产生补充激励的声门模块。
        """
        self._validate_inputs(mel, f0)
        if not self.generator.mini_nsf:
            raise ValueError("外部 source 仅支持 mini_nsf 生成器")
        expected = (mel.shape[0], 1, mel.shape[1] * self.generator.upp)
        if not isinstance(source, torch.Tensor) or tuple(source.shape) != expected:
            raise ValueError(f"source 必须为 [B,1,T*generator.upp]，预期形状为 {expected}")
        if not source.is_floating_point():
            raise TypeError("source 必须为实数浮点张量")
        if source.device != self.device:
            raise ValueError("source、mel、f0 与声码器必须位于同一设备，请在调用前显式移动")
        self._check_numeric(torch.isfinite(source).all(), ValueError, "source 包含 NaN 或 Inf")
        dtype = next(self.generator.parameters()).dtype
        with torch.autocast(device_type=mel.device.type, enabled=False):
            audio = self.generator(mel.transpose(1, 2).to(dtype=dtype),
                                   f0.to(dtype=dtype), source=source.to(dtype=dtype))
        return self._validate_output(audio, mel)
