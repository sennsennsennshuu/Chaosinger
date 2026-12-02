"""将两张冻结分析图的逐帧清浊分数对齐到已有乐句的采样轴。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from basics.config import AnalysisConfig, project_path


SAMPLE_RATE = 48_000
HOP = 480
VOICING_INDEX = 1
SCHEMA = 'chaosinger.periodicity-proxy.v2'
# 仅保留可清楚解释的原始观察通道；接触商估计仍是独立的声学代理。
ACOUSTIC_INDICES = (2, *range(5, 13))
ACOUSTIC_NAMES = ('egg_contact_quotient', *(f'hf_harmonic_db_{i}' for i in range(4)),
                  *(f'hf_aperiodic_db_{i}' for i in range(4)))
BANDS_HZ = ((6000, 8000), (8000, 12000), (12000, 16000), (16000, 20000))
SCORE_NAMES = ('analyzer_voicing', 'pitch_voicing', 'analyzer_quality', 'disagreement', 'periodicity_proxy')
MASK_NAMES = ('analyzer_valid', 'pitch_valid', 'signal_present', 'consensus_known', 'consensus_periodic')
# 组内顺序直接对应导出图的平面张量，不能按名字字典序排列。
ARTICULATORY_GROUPS = {'mri': (0, 24), 'ultrasound': (24, 88), 'ema': (88, 106)}
ARTICULATORY_NAMES = tuple(name for stem, width in (
    ('tmri_image_profile', 24), ('uti_tongue_contour', 64), ('ema_articulator_xyz', 18))
    for name in (f'{stem}_{index}' for index in range(width)))
ARTICULATORY_START = 13
ARTICULATORY_FIELDS = ('articulation', 'articulation_quality', 'articulation_valid')


def file_sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _clock(metadata):
    audio = metadata['audio']
    if (audio['sample_rate'], audio['hop_samples'], audio['frame_origin'], audio['frame_count']) != (
            SAMPLE_RATE, HOP, 'center_at_sample_0', 'floor(N/480)+1'):
        raise ValueError('分析图必须使用以录音采样点 0 为原点的 48 kHz / 480 网格')


class PeriodicityAnalyzer:
    """专用图只取独立清浊输出；共享录音与时钟，不读取或比较任何 F0 预测。"""

    def __init__(self, config: AnalysisConfig, *, cpu_threads: int):
        import onnxruntime as ort

        self.binding = {}
        sessions = []
        for role, model, spec, output_names in (
                ('analyzer', config.analyzer_model, config.analyzer_metadata,
                 ('observations', 'quality_scores', 'frame_times_s', 'valid_frames')),
                ('pitch', config.pitch_model, config.pitch_metadata,
                 ('voicing_probability', 'frame_times_s', 'valid_frames'))):
            graph = project_path(model, output=True)
            metadata_bytes = project_path(spec, output=True).read_bytes()
            metadata = json.loads(metadata_bytes)
            if metadata['format'] != f'chaosinger.{role}.export.v1':
                raise ValueError(f'{role} 的模型元数据格式不符')
            _clock(metadata)
            graph_sha = file_sha256(graph)
            if graph_sha != metadata['files'][f'{role}.onnx']['sha256']:
                raise ValueError(f'{role} 的 ONNX 与交付元数据 SHA 不符')
            if role == 'analyzer':
                observed = metadata['observations']
                voicing = observed['voicing']
                if (observed['names'][VOICING_INDEX] != 'voicing'
                        or observed['available'][VOICING_INDEX] is not True
                        or voicing['index'] != VOICING_INDEX
                        or voicing['statistically_calibrated_probability'] is not False):
                    raise ValueError('主分析图缺少预期的 voicing 代理输出')
                if (tuple(observed['names'][i] for i in ACOUSTIC_INDICES) != ACOUSTIC_NAMES
                        or not all(observed['available'][i] is True for i in ACOUSTIC_INDICES)
                        or tuple(map(tuple, metadata['source_bandwidth']['hf_bands_hz'])) != BANDS_HZ):
                    raise ValueError('主分析图的接触商或高频通道与契约不符')
                self.observation_dimension = observed['dimension']
                if (self.observation_dimension != ARTICULATORY_START + len(ARTICULATORY_NAMES)
                        or tuple(observed['names'][ARTICULATORY_START:]) != ARTICULATORY_NAMES
                        or len(observed['available']) != self.observation_dimension
                        or not all(flag is True for flag in observed['available'][ARTICULATORY_START:])
                        or metadata['quality_scores']['statistically_calibrated_probability'] is not False):
                    raise ValueError('主分析图的构音通道顺序、可用性或质量分数契约不符')
            elif metadata['voicing_probability'] != {
                    'statistically_calibrated': False, 'meaning': 'sigmoid_of_independent_voicing_logit'}:
                raise ValueError('专用分析图缺少预期的独立清浊分数')
            options = ort.SessionOptions()
            options.intra_op_num_threads = cpu_threads
            options.inter_op_num_threads = 1
            # 使用已核对的模型字节建图，避免 SHA 校验与另一次打开模型路径分离。
            graph_bytes = graph.read_bytes()
            if hashlib.sha256(graph_bytes).hexdigest() != graph_sha:
                raise ValueError(f'{role} 的 ONNX 在读取期间变化')
            session = ort.InferenceSession(graph_bytes, sess_options=options, providers=['CPUExecutionProvider'])
            inputs = {value.name: value.type for value in session.get_inputs()}
            if inputs != {'waveform': 'tensor(float)', 'sample_lengths': 'tensor(int64)'}:
                raise ValueError(f'{role} ONNX 的输入契约不符')
            if not set(output_names) <= {value.name for value in session.get_outputs()}:
                raise ValueError(f'{role} ONNX 的输出契约不符')
            self.binding[role] = {'graph_sha256': graph_sha,
                                  'metadata_sha256': hashlib.sha256(metadata_bytes).hexdigest()}
            sessions.append((session, output_names))
        self.sessions = tuple(sessions)
        self.run_options = ort.RunOptions()
        # ORT 只沿被请求输出的依赖执行；专用图不取 F0、频率分类或局部概率质量。
        self.run_options.only_execute_path_to_fetches = True
        self.runtime_version = ort.__version__

    def observe(self, waveform: np.ndarray, *, include_periodicity: bool = True):
        """只跑一次主图。旧观察已验签时，回填可以跳过专用清浊图。"""
        if (waveform.ndim != 1 or waveform.dtype != np.float32 or not len(waveform)
                or not np.isfinite(waveform).all()):
            raise ValueError('分析输入必须为非空且有限的 48 kHz float32 单声道')
        frame_count = len(waveform) // HOP + 1
        clock = np.arange(frame_count, dtype=np.float64) * (HOP / SAMPLE_RATE)
        inputs = {'waveform': np.ascontiguousarray(waveform[None]),
                  'sample_lengths': np.array([len(waveform)], dtype=np.int64)}
        (main, main_names), (pitch, pitch_names) = self.sessions
        main_obs, main_qual, main_time, main_valid = main.run(list(main_names), inputs, self.run_options)
        def check_clock(time, valid):
            if (time.dtype != np.float64 or time.shape != clock.shape
                    or not np.allclose(time, clock, rtol=0., atol=1e-9)
                    or valid.dtype != np.bool_ or valid.shape != (1, frame_count)):
                raise ValueError('分析图的逐帧时标或有效掩码不符')

        check_clock(main_time, main_valid)
        if (main_obs.shape != (1, frame_count, self.observation_dimension)
                or main_qual.shape != main_obs.shape or main_obs.dtype != np.float32
                or main_qual.dtype != np.float32):
            raise ValueError('主分析图的逐帧观察形状或类型不符')
        if not include_periodicity:
            return main_obs[0], main_qual[0], main_valid[0], None
        pitch_voice, pitch_time, pitch_valid = pitch.run(list(pitch_names), inputs, self.run_options)
        check_clock(pitch_time, pitch_valid)
        if pitch_voice.shape != (1, frame_count) or pitch_voice.dtype != np.float32:
            raise ValueError('专用分析图的逐帧清浊形状或类型不符')
        scores = np.column_stack((main_obs[0, :, VOICING_INDEX], pitch_voice[0], main_qual[0, :, VOICING_INDEX]))
        validity = np.column_stack((main_valid[0], pitch_valid[0]))
        for col, mask in ((0, validity[:, 0]), (1, validity[:, 1]), (2, validity[:, 0])):
            values = scores[mask, col]
            # 两图使用 sigmoid；ORT float32 的末位舍入可能返回紧邻 1 的下一个表示值。
            # 只把这一 ULP 级误差收回合法区间。旧版本成功接收的合法值不发生数值变化。
            epsilon = np.finfo(np.float32).eps
            if not (scores.dtype == np.float32 and np.isfinite(values).all()
                    and np.all((values >= -epsilon) & (values <= 1. + epsilon))):
                raise ValueError('分析图返回了非法的有效代理分数')
            np.clip(values, 0., 1., out=values)
            scores[mask, col] = values
        return main_obs[0], main_qual[0], main_valid[0], (scores, validity)


def _brackets(frames: int, frame_samples: np.ndarray, sample_rate: int):
    """固定有理网格上的两端索引、插值权重和右侧支持。"""
    # 以 100 Hz 分析帧为单位计算整数商余，避免恰好落点时多拿无效的相邻帧。
    ticks = frame_samples.astype(np.int64) * (SAMPLE_RATE // HOP)
    left, remainder = np.divmod(ticks, sample_rate)
    right = left + (remainder != 0)
    if np.any(left < 0) or np.any(left >= frames):
        raise ValueError('乐句帧超出所属录音的分析时间轴')
    windows_valid = right < frames
    # 最后不足一个分析 hop 的部分没有右支撑。保留帧数，但其观察明确未知。
    np.minimum(right, frames - 1, out=right)
    return left, right, remainder[:, None] / sample_rate, windows_valid


def signal_support(waveform: np.ndarray, frame_samples: np.ndarray, *, sample_rate: int,
                   minimum_rms_dbfs: float) -> np.ndarray:
    """在原采样边界内判断可观测信号，供两种分析载荷共用。"""
    # 在已有采样轴的每个中心点测量 20 ms 局部 RMS。两端只计实际样本，
    # 避免把静音或没有有效插值支撑的帧当成已确认的清辅音。
    signal_center = (frame_samples.astype(np.int64) * SAMPLE_RATE + sample_rate // 2) // sample_rate
    first = np.maximum(signal_center - HOP, 0)
    last = np.minimum(signal_center + HOP, len(waveform))
    # 只累计记录自身的能量；双精度前缀和可减轻长录音中两邻值相减的误差。
    energy = np.empty(len(waveform) + 1, dtype=np.float64)
    energy[0] = 0.
    np.cumsum(np.square(waveform, dtype=np.float64), out=energy[1:])
    return ((last > first) & ((energy[last] - energy[first])
                                 >= np.maximum(1, last - first) * 10. ** (minimum_rms_dbfs / 10.)))


def align_periodicity(scores: np.ndarray, validity: np.ndarray, waveform: np.ndarray,
                      frame_samples: np.ndarray, *, sample_rate: int,
                      minimum_rms_dbfs: float, threshold: float) -> dict[str, np.ndarray]:
    """只有双方同向且信号足够时发布周期性共识。"""
    left, right, alpha, supported = _brackets(len(scores), frame_samples, sample_rate)
    aligned_validity = validity[left] & validity[right] & supported[:, None]
    # 无效端点可能为 NaN；先清理无效原始值，掩码仍由原输入显式传递。
    scores = np.where(validity[:, [0, 1, 0]], scores, 0.)
    aligned = ((1. - alpha) * scores[left] + alpha * scores[right]).astype(np.float32)
    main_valid, pitch_valid = aligned_validity.T
    scores_out = np.zeros((len(frame_samples), len(SCORE_NAMES)), dtype=np.float32)
    scores_out[:, :3] = np.where(aligned_validity[:, [0, 1, 0]], aligned, 0.)

    signal = signal_support(waveform, frame_samples, sample_rate=sample_rate,
                            minimum_rms_dbfs=minimum_rms_dbfs)
    both = main_valid & pitch_valid
    voice = scores_out[:, :2]
    high = both & signal & (voice >= threshold).all(axis=1)
    low = both & signal & (voice <= 1. - threshold).all(axis=1)
    known = high | low
    scores_out[:, 3] = np.where(both, np.abs(voice[:, 0] - voice[:, 1]), 0.)
    scores_out[:, 4] = np.where(known, voice.mean(axis=1), 0.)
    masks = np.column_stack((main_valid, pitch_valid, signal, known, high))
    return {'scores': scores_out, 'masks': masks}


def align_acoustic(acoustic: np.ndarray, quality: np.ndarray, valid: np.ndarray,
                   frame_samples: np.ndarray, *, sample_rate: int, source_rate: int,
                   signal_present: np.ndarray, periodic: np.ndarray) -> dict[str, np.ndarray]:
    """保存 CQ 和四段谐波/栅格间能量及掩码，未知值由掩码区分。"""
    left, right, alpha, supported = _brackets(len(acoustic), frame_samples, sample_rate)
    allowed = np.asarray([high <= min(source_rate, SAMPLE_RATE) / 2 for _, high in BANDS_HZ])
    available = np.concatenate(([True], allowed, allowed))
    finite = np.isfinite(acoustic) & np.isfinite(quality) & (quality >= 0.) & (quality <= 1.)
    finite[:, 0] &= (acoustic[:, 0] >= 0.) & (acoustic[:, 0] <= 1.)
    valid = finite & valid[:, None] & available[None]
    aligned_valid = valid[left] & valid[right] & supported[:, None] & signal_present[:, None]
    # 只在可支持周期的帧保留 CQ 及谐波能量代理。原始采样率只提供带宽上界。
    aligned_valid[:, :5] &= periodic[:, None]
    clean = np.where(valid, acoustic, 0.)
    aligned = (1. - alpha) * clean[left] + alpha * clean[right]
    return {'acoustic': np.where(aligned_valid, aligned, 0.).astype('<f4'),
            'acoustic_quality': np.where(aligned_valid, np.minimum(quality[left], quality[right]), 0.).astype('<f4'),
            'acoustic_valid': aligned_valid}


def align_articulation(observations: np.ndarray, quality: np.ndarray, valid: np.ndarray,
                       frame_samples: np.ndarray, *, sample_rate: int,
                       signal_present: np.ndarray) -> dict[str, np.ndarray]:
    """保存各坐标的原预测尺度，只有两端均有证据才对齐到乐句采样轴。"""
    left, right, alpha, supported = _brackets(len(observations), frame_samples, sample_rate)
    usable = (np.isfinite(observations) & np.isfinite(quality)
              & (quality > 0.) & (quality <= 1. + 4. * np.finfo(np.float32).eps) & valid[:, None])
    mask = usable[left] & usable[right] & (supported & signal_present)[:, None]
    # 清音也可以有构音。只在排序损失中使用同音素的稳定有声片段。
    values = np.where(usable, observations, 0.)
    aligned = (1. - alpha) * values[left] + alpha * values[right]
    scores = np.minimum(quality[left], quality[right]).clip(0., 1.)
    return dict(zip(ARTICULATORY_FIELDS, (
        np.where(mask, aligned, 0.).astype('<f4'), np.where(mask, scores, 0.).astype('<f4'), mask), strict=True))
