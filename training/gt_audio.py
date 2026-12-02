"""固定验证集原录音的 TensorBoard GT，不加载模型、教师、声码器或训练缓存。"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import soundfile as sf

from basics.config import project_path


def _positive_integer(value, name, *, zero=False):
    """样本坐标只接受真实整数，防止隐式取整或布尔值掩盖数据问题。"""
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f'{name} 必须为{"非负" if zero else "正"}整数')
    return value


def read_original_segment(record):
    """按预处理乐句坐标读取原文件，保留源采样率和真实尾样本，不读 padding。

    预处理坐标属于重采样后的时间轴；这里只映射回原采样位置而不重采样。
    最终乐句完整保留源文件尾部，因此不把 floor(T/hop)*hop 冒充原样本数。
    """
    if record.get('split') != 'valid':
        raise ValueError('GT 只能来自正式验证清单，不能以训练录音代替')
    segment = record['metadata']['segment']
    rate = _positive_integer(segment['sample_rate'], 'segment.sample_rate')
    start = _positive_integer(segment['start_sample'], 'segment.start_sample', zero=True)
    stop = _positive_integer(segment['end_sample'], 'segment.end_sample')
    count = _positive_integer(segment['num_samples'], 'segment.num_samples')
    source_count = _positive_integer(segment['source_num_samples'], 'segment.source_num_samples')
    if stop <= start or stop > source_count or stop - start != count:
        raise ValueError('GT 乐句的原始样本边界与真实样本数不一致')
    path = project_path(record['audio'])
    before = path.stat()
    with sf.SoundFile(path) as handle:
        source_rate = int(handle.samplerate)
        # 用整数四舍五入映射同一时间边界，避免浮点秒数造成一采样偏移。
        native_start = (start * source_rate * 2 + rate) // (2 * rate)
        native_stop = (stop * source_rate * 2 + rate) // (2 * rate)
        if stop == source_count:
            native_stop = handle.frames
        expected_count = (handle.frames * rate + source_rate - 1) // source_rate
        if abs(expected_count - source_count) > 1:
            raise ValueError('原录音时长与正式乐句时间轴不符，不能发布错位 GT')
        if not 0 <= native_start < native_stop <= handle.frames:
            raise ValueError('GT 原录音的采样范围越界')
        handle.seek(native_start)
        wave = handle.read(native_stop - native_start, dtype='float32', always_2d=True)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('读取 GT 期间原录音被替换')
    if len(wave) != native_stop - native_start or not np.isfinite(wave).all():
        raise ValueError('GT 原录音含非有限值或实际长度不足')
    # 与预处理相同：多通道明确取平均，只供单声道试听；原文件不改动。
    mono = wave[:, 0].copy() if wave.shape[1] == 1 else wave.mean(axis=1, dtype=np.float64).astype(np.float32)
    return mono, source_rate, {'source_start_sample': native_start, 'source_end_sample': native_stop,
                               'source_channels': wave.shape[1], 'sample_count': len(mono)}


def publish_ground_truth(monitor, records: Sequence[dict], count: int):
    """沿用验证清单的原顺序，编号与固定 sample_00 等试听一一对应。

    不使用随机采样，不接触训练 sampler/RNG；恢复仍写相同标签和零步。
    GT 本身不随权重变化，因此无需等待每 4000 步的生成预览时点。
    """
    _positive_integer(count, 'num_valid_plots', zero=True)
    if not monitor.enabled or not count:
        return {'status': 'disabled', 'step': 0, 'samples': []}
    samples = []
    for index, record in enumerate(records[:count]):
        audio, rate, geometry = read_original_segment(record)
        tag = f'gt_{index}'
        levels = monitor.log_ground_truth(tag, audio, sample_rate=rate)
        samples.append({'tag': tag, 'uid': record['uid'], 'audio': record['audio'],
                        'sample_rate': rate, **geometry,
                        'gain_linear': levels['gain_linear'], 'gain_db': levels['gain_db']})
    monitor.flush()
    return {'status': 'published', 'step': 0, 'samples': samples}
