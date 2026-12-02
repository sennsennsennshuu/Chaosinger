"""单一实验的 TensorBoard 监控，不参与模型前向、反向或训练调度。

标量、图像、音频共享同一个 SummaryWriter；不使用 add_scalars，避免其
自动创建额外 run。试听只施加参考/生成共用的衰减，不修改原始波形。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Integral, Real
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch


MEDIA_INTERVAL_STEPS = 4000


def acoustic_scalar_tag(tag: str) -> bool:
    """ACO 面板只显示实际优化目标、优化状态及声学验证误差。

    清浊音和音高在拆分模型中是固定的外部条件，不能把它们的误差曲线
    当作 ACO 的学习成果；机器容量、曝光计数和试听量化参数保留在 JSON
    审计记录中，不再挤入 Scalars。VAR 与未指定任务的监控维持原接口。
    """
    parts = tag.split('/')
    if len(parts) == 3 and parts[0] in ('train', 'valid') and parts[1] == 'loss':
        return parts[2] in {
            'total', 'prior_mel', 'flow', 'waveform', 'flow_weight',
            'waveform_weight', 'teacher_ratio',
            # 新终点项属于 ACO 实际优化目标；帧计数仍留在审计日志。
            'flow_endpoint_full', 'flow_endpoint_low',
            'flow_endpoint_full_weight', 'flow_endpoint_low_weight',
            # 新代理是实际优化项；有效帧/频带数量仍只进入开发审计。
            'flow_velocity_terminal', 'flow_velocity_terminal_weight',
            'singing_texture', 'singing_texture_weight',
            'singing_high_frequency_envelope', 'singing_spectral_contrast',
            'singing_temporal_modulation', 'flow_singing_texture',
            'flow_singing_texture_weight', 'flow_singing_envelope',
            'flow_singing_contrast', 'flow_singing_modulation',
            # 仅实际开启目标时由metrics发出；关闭时没有空表或伪零值。
            'singing_structure', 'singing_structure_weight',
            'singing_structure_temporal', 'singing_structure_crossband', 'singing_structure_midband',
            'flow_singing_structure', 'flow_singing_structure_weight',
            'flow_singing_structure_temporal', 'flow_singing_structure_crossband',
            'flow_singing_structure_midband',
            'flow_singing_endpoint', 'flow_singing_endpoint_texture',
            'flow_singing_endpoint_texture_weight', 'flow_singing_endpoint_envelope',
            'flow_singing_endpoint_contrast', 'flow_singing_endpoint_modulation',
            'flow_singing_endpoint_structure', 'flow_singing_endpoint_structure_weight',
            'flow_singing_endpoint_temporal', 'flow_singing_endpoint_crossband',
            'flow_singing_endpoint_midband',
        }
    if tag in {'train/lr', 'train/lr_next', 'train/metrics/gradient_norm', 'train/metrics/epoch'}:
        return True
    if tag.startswith('train/lr_groups/'):
        return True
    return (len(parts) == 4 and parts[:2] == ['valid', 'routes']
            and parts[2] in ('observed_conditions', 'predicted_conditions') and parts[3] == 'mel_l1')


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    """拒绝布尔值，避免 True 被悄悄当成步号或采样率 1。"""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} 必须为不小于 {minimum} 的整数')
    return int(value)


def _number(value: Any, name: str) -> float:
    """只接受有限实标量；脱离计算图后读取，不保留训练张量引用。"""
    if isinstance(value, torch.Tensor):
        if value.ndim != 0:
            raise ValueError(f'{name} 必须为标量张量')
        value = value.detach().cpu().item()
    if not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f'{name} 必须为有限实数')
    return float(value)


def _tag(value: str) -> str:
    """保持标签层次明确，拒绝空路径与不可见控制字符。"""
    if (not isinstance(value, str) or not value or value != value.strip('/')
            or any(not part for part in value.split('/'))
            or any(ord(character) < 32 for character in value)):
        raise ValueError('TensorBoard 标签需要为非空、无空层级的字符串')
    return value


def _flatten(values: Mapping[str, Any], prefix: str) -> dict[str, float]:
    """展开所有损失/指标，允许尚无数值的 None，不静默吞掉字符串或 NaN。"""
    if not isinstance(values, Mapping):
        raise TypeError('TensorBoard 指标必须为字典或其它 Mapping')
    result: dict[str, float] = {}

    def visit(items: Mapping[str, Any], parent: str) -> None:
        for key, value in items.items():
            name = f'{parent}/{_tag(key)}' if parent else _tag(key)
            if isinstance(value, Mapping):
                visit(value, name)
            elif value is not None:
                if name in result:
                    raise ValueError(f'TensorBoard 标签重复: {name}')
                result[name] = _number(value, name)

    visit(values, prefix)
    return result


def _array(value: Any, name: str) -> np.ndarray:
    """只读转换；CPU/GPU 张量均 detach，bfloat16 在 CPU 转 float32。"""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        value = value.numpy()
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} 不能转为数值数组') from error
    if array.dtype.kind not in 'fiu' or not np.isfinite(array).all():
        raise ValueError(f'{name} 必须为有限实数数组')
    return array


def _mel_pair(reference: Any, generated: Any) -> tuple[np.ndarray, dict[str, float]]:
    """共用色阶，上为参考、下为生成；禁止分别归一化掩盖频谱差异。"""
    first = _array(reference, 'reference_mel')
    second = _array(generated, 'generated_mel')
    if first.ndim != 2 or first.size == 0 or first.shape != second.shape:
        raise ValueError('参考/生成 Mel 必须同为非空且等形状的 [时间帧, Mel频带]')
    lower = min(float(first.min()), float(second.min()))
    upper = max(float(first.max()), float(second.max()))
    span = upper - lower
    # 常量谱图仍保留原值范围的记录，不能除以零，也不制造对比度。
    scale = span if span else 1.0
    first_image = ((first.astype(np.float64) - lower) / scale).T[::-1]
    second_image = ((second.astype(np.float64) - lower) / scale).T[::-1]
    separator = np.ones((1, first.shape[0]), dtype=np.float64)
    image = np.concatenate((first_image, separator, second_image), axis=0).astype(np.float32)
    return image, {'mel_min': lower, 'mel_max': upper}


def _audio_pair(reference: Any, generated: Any, sample_rate: int,
                peak_limit: float) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """每一对只计算一个向下增益，保持长度、时序和参考/生成响度关系。"""
    sample_rate = _integer(sample_rate, 'sample_rate', minimum=1)
    ceiling = _number(peak_limit, 'peak_limit')
    if isinstance(peak_limit, (bool, np.bool_)) or not 0 < ceiling < 1:
        raise ValueError('peak_limit 必须位于 (0,1)，为试听量化留出余量')
    waves: list[np.ndarray] = []
    for name, value in (('reference_audio', reference), ('generated_audio', generated)):
        audio = _array(value, name)
        if audio.ndim == 1:
            audio = audio[None, :]
        # SummaryWriter 的 Audio 插件仅支持单声道；不擅自混音或把 [N,1] 误读。
        if audio.ndim != 2 or audio.shape[0] != 1 or audio.shape[1] < 1:
            raise ValueError(f'{name} 必须为非空单声道 [N] 或 [1,N]')
        waves.append(audio.astype(np.float64, copy=False))
    first_peak, second_peak = (float(np.max(np.abs(wave))) for wave in waves)
    peak = max(first_peak, second_peak)
    gain = min(1.0, ceiling / peak) if peak else 1.0
    # 新建数组，禁止原地缩放训练目标或持有带梯度的波形。
    scaled = [np.ascontiguousarray(wave * gain, dtype=np.float32) for wave in waves]
    if any(not np.isfinite(wave).all() or float(np.max(np.abs(wave))) >= 1 for wave in scaled):
        raise ValueError('试听波形缩放后仍超出 PCM 可表示范围')
    details = {
        'gain_linear': gain, 'gain_db': 20.0 * math.log10(gain),
        'reference_peak': first_peak, 'generated_peak': second_peak,
        'peak_limit': ceiling, 'sample_rate': sample_rate,
        'reference_samples': waves[0].shape[1], 'generated_samples': waves[1].shape[1],
    }
    return scaled[0], scaled[1], details


class TensorBoardMonitor:
    """向单个实验目录写 Scalars/Images/Audio，可禁用并支持恢复清除重复步。

    purge_step 指首个将重新执行/记录的步数，不是已提交 checkpoint 的步数。
    本类不生成声音、不实例化声码器、不改变 RNG、不判断验证或媒体调度时机。
    """

    def __init__(self, log_dir: str | Path, *, enabled: bool = True,
                 purge_step: int | None = None, max_queue: int = 10,
                 flush_secs: float = 30, media_every: int = MEDIA_INTERVAL_STEPS,
                 task: str | None = None):
        if not isinstance(enabled, bool):
            raise ValueError('enabled 必须为布尔值')
        if purge_step is not None:
            purge_step = _integer(purge_step, 'purge_step')
        _integer(max_queue, 'max_queue', minimum=1)
        interval = _number(flush_secs, 'flush_secs')
        if interval <= 0:
            raise ValueError('flush_secs 必须大于零')
        self.log_dir = Path(log_dir)
        if task not in (None, 'unified', 'variance', 'acoustic'):
            raise ValueError('TensorBoard task 必须为 unified、variance、acoustic 或 None')
        self.task = task
        self.enabled = enabled
        self.media_every = _integer(media_every, 'media_every', minimum=1)
        self._lock = threading.RLock()
        self._closed = False
        self._writer = None
        if enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as error:
                raise RuntimeError('TensorBoard 依赖未安装，请按项目 requirements.txt 安装') from error
            self._writer = SummaryWriter(log_dir=str(self.log_dir), purge_step=purge_step,
                                         max_queue=max_queue, flush_secs=interval)

    def _active(self) -> bool:
        if self._closed:
            raise RuntimeError('TensorBoardMonitor 已关闭')
        return self.enabled

    def media_due(self, step: int) -> bool:
        """辅助主线程按真实优化器更新数调度，默认每 4000 步且不包含第零步。"""
        step = _integer(step, 'step')
        return self.enabled and step > 0 and step % self.media_every == 0

    def log_scalars(self, values: Mapping[str, Any], step: int, *, prefix: str = '',
                    walltime: float | None = None) -> dict[str, float]:
        """写全量嵌套数值字典，先验证整批再提交，返回实际标签与数值。"""
        with self._lock:
            if not self._active():
                return {}
            step = _integer(step, 'step')
            flattened = _flatten(values, _tag(prefix) if prefix else '')
            if self.task == 'acoustic':
                flattened = {tag: value for tag, value in flattened.items() if acoustic_scalar_tag(tag)}
            if walltime is not None:
                walltime = _number(walltime, 'walltime')
            for tag, value in flattened.items():
                self._writer.add_scalar(tag, value, step, walltime=walltime)
            return flattened

    def log_training(self, losses: Mapping[str, Any], step: int, *,
                     learning_rate: float | None = None,
                     learning_rates: Sequence[float] | Mapping[str, float] | None = None,
                     learning_rate_next: float | None = None,
                     extra: Mapping[str, Any] | None = None) -> dict[str, float]:
        """记录全部训练损失、实际使用/下一步 LR、所有参数组 LR 和额外指标。"""
        payload: dict[str, Any] = {'loss': losses, 'lr': learning_rate, 'lr_next': learning_rate_next}
        if learning_rates is not None:
            if isinstance(learning_rates, Mapping):
                payload['lr_groups'] = learning_rates
            elif isinstance(learning_rates, Sequence) and not isinstance(learning_rates, (str, bytes)):
                payload['lr_groups'] = {f'group_{index}': value for index, value in enumerate(learning_rates)}
            else:
                raise TypeError('learning_rates 必须为各参数组 LR 的序列或字典')
        if extra is not None:
            payload['metrics'] = extra
        return self.log_scalars(payload, step, prefix='train')

    # 提供简短别名，但两者写入完全相同的目录与标签，不新建 run。
    log_train = log_training

    def log_validation(self, losses: Mapping[str, Any], step: int, *,
                       routes: Mapping[str, Any] | None = None,
                       extra: Mapping[str, Any] | None = None) -> dict[str, float]:
        """分别记录目标损失与先验/后验/自由生成等路线指标，保留调用者命名。"""
        payload: dict[str, Any] = {'loss': losses}
        if routes is not None:
            payload['routes'] = routes
        if extra is not None:
            payload['metrics'] = extra
        return self.log_scalars(payload, step, prefix='valid')

    def log_image(self, tag: str, image: Any, step: int, *, dataformats: str = 'HWC') -> None:
        """写 uint8 或 [0,1] 浮点图像；拒绝依靠插件静默截断越界图像。"""
        with self._lock:
            if not self._active():
                return
            step, tag = _integer(step, 'step'), _tag(tag)
            values = _array(image, 'image')
            if dataformats not in ('HW', 'HWC', 'CHW') or values.ndim != len(dataformats) or not values.size:
                raise ValueError('图像维度需符合 HW、HWC 或 CHW')
            if 'C' in dataformats and values.shape[dataformats.index('C')] not in (1, 3, 4):
                raise ValueError('图像通道数必须为 1、3 或 4')
            if values.dtype != np.uint8 and (values.dtype.kind != 'f' or values.min() < 0 or values.max() > 1):
                raise ValueError('图像必须为 uint8 或位于 [0,1] 的浮点值')
            self._writer.add_image(tag, np.ascontiguousarray(values), step, dataformats=dataformats)

    def log_spectrogram_pair(self, tag: str, reference: Any, generated: Any,
                             step: int) -> dict[str, float]:
        """写共同色阶 Mel 对比及色阶上下限，不安装 matplotlib。"""
        with self._lock:
            if not self._active():
                return {}
            image, details = _mel_pair(reference, generated)
            self.log_image(tag, image, step, dataformats='HW')
            self.log_scalars(details, step, prefix=f'{tag}/scale')
            return details

    def log_audio_pair(self, tag: str, reference: Any, generated: Any, step: int, *,
                       sample_rate: int, peak_limit: float = 0.98) -> dict[str, Any]:
        """写同增益的参考/生成试听，返回缩放收据；不做降噪或响度匹配。"""
        with self._lock:
            if not self._active():
                return {}
            step, tag = _integer(step, 'step'), _tag(tag)
            first, second, details = _audio_pair(reference, generated, sample_rate, peak_limit)
            self._write_audio_pair(tag, first, second, step, details)
            return details

    def log_ground_truth(self, tag: str, audio: Any, *, sample_rate: int) -> dict[str, Any]:
        """原录音独立于生成发布；固定零步避免恢复时把静态 GT 当作未来数据清除。"""
        with self._lock:
            if not self._active():
                return {}
            tag = _tag(tag)
            # 复用已有安全 PCM 试听规则，只有必要时衰减；不制作假生成对照。
            reference, _, details = _audio_pair(audio, audio, sample_rate, 0.98)
            self._writer.add_audio(tag, reference, 0, sample_rate=details['sample_rate'])
            # GT 只发布 Audio；增益与几何由调用者保留在 JSON 日志，不混入 Scalars。
            return details

    def log_acoustic_preview(self, tag: str, step: int, *, reference_mel: Any,
                             auxiliary_mel: Any, diffusion_mel: Any, reference_audio: Any,
                             auxiliary_audio: Any, diffusion_audio: Any, sample_rate: int,
                             flow_active: bool) -> dict[str, Any]:
        """一个验证样本的 aux/diff/gt 三联试听；三者只用同一个向下增益。

        aux 走粗 Mel，diff 真正执行浅层 Reflow，gt 使用原录音而非声码器
        重建。幅度、采样几何和 Reflow 是否已开始训练写回收据，不写 Scalars。
        """
        with self._lock:
            if not self._active():
                return {}
            step, tag = _integer(step, 'step'), _tag(tag)
            aux_image, aux_scale = _mel_pair(reference_mel, auxiliary_mel)
            diff_image, diff_scale = _mel_pair(reference_mel, diffusion_mel)
            # 先检查全部输入，防止部分发布以后才发现第三份音频损坏。
            _, _, aux_details = _audio_pair(reference_audio, auxiliary_audio, sample_rate, .98)
            _, _, diff_details = _audio_pair(reference_audio, diffusion_audio, sample_rate, .98)
            gain = min(aux_details['gain_linear'], diff_details['gain_linear'])
            waves = {}
            for name, value in (('gt', reference_audio), ('aux', auxiliary_audio), ('diff', diffusion_audio)):
                wave = _array(value, name)
                waves[name] = np.ascontiguousarray(wave.reshape(1, -1) * gain, dtype=np.float32)
            if len({value.shape for value in waves.values()}) != 1:
                raise ValueError('aux/diff/gt 必须对应同一条乐句的完整采样长度')
            root = f'preview/{tag}'
            self.log_image(f'{root}/aux_mel', aux_image, step, dataformats='HW')
            self.log_image(f'{root}/diff_mel', diff_image, step, dataformats='HW')
            for name, wave in waves.items():
                self._writer.add_audio(f'{root}/{name}', wave, step, sample_rate=sample_rate)
            return {'step': step, 'tag': tag, 'gain_linear': gain,
                    'gain_db': 20. * math.log10(gain), 'sample_rate': sample_rate,
                    'samples': waves['gt'].shape[1], 'flow_training_active': bool(flow_active),
                    'reference_is_original_recording': True,
                    'reference_peak': aux_details['reference_peak'],
                    'auxiliary_peak': aux_details['generated_peak'],
                    'diffusion_peak': diff_details['generated_peak'],
                    'aux_mel_scale': aux_scale, 'diff_mel_scale': diff_scale}

    def _write_audio_pair(self, tag: str, reference: np.ndarray, generated: np.ndarray,
                          step: int, details: dict[str, Any]) -> None:
        # SummaryWriter 内置试听编码为 PCM16，不作为产品 PCM24 音频导出入口。
        self._writer.add_audio(f'{tag}/reference', reference, step, sample_rate=details['sample_rate'])
        self._writer.add_audio(f'{tag}/generated', generated, step, sample_rate=details['sample_rate'])
        self.log_scalars(details, step, prefix=f'{tag}/levels')

    def log_preview(self, tag: str, step: int, *, reference_mel: Any, generated_mel: Any,
                    reference_audio: Any, generated_audio: Any, sample_rate: int,
                    peak_limit: float = 0.98) -> dict[str, Any]:
        """一次发布固定样本的 Mel 与试听；媒体生成与 4000 步调度由主线程负责。"""
        with self._lock:
            if not self._active():
                return {}
            step, tag = _integer(step, 'step'), _tag(tag)
            # 先验证两类媒体，再写事件，避免坏音频留下只有图像的假成功记录。
            image, scale = _mel_pair(reference_mel, generated_mel)
            reference, generated, levels = _audio_pair(reference_audio, generated_audio, sample_rate, peak_limit)
            root = f'preview/{tag}'
            self.log_image(f'{root}/mel', image, step, dataformats='HW')
            self.log_scalars(scale, step, prefix=f'{root}/mel_scale')
            self._write_audio_pair(root, reference, generated, step, levels)
            return {'step': step, 'tag': tag, **scale, **levels}

    def flush(self) -> None:
        """显式发布到事件文件，便于验证结束或 checkpoint 提交后立即查看。"""
        with self._lock:
            if self._active():
                self._writer.flush()

    def close(self) -> None:
        """重复关闭安全，flush 与异步事件线程回收均由官方 writer 完成。"""
        with self._lock:
            if not self._closed:
                try:
                    if self._writer is not None:
                        self._writer.close()
                finally:
                    self._closed = True

    def __enter__(self) -> TensorBoardMonitor:
        self._active()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
