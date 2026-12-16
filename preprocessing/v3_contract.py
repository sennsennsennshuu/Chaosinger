"""v3 离线标注的真实模型契约与只读 ONNX 执行器。

本模块独立于旧声乐状态注册表。119 是模型实际输出宽度，117 是有训练
标签的通道数；两者不能混用。3/4 两维始终保持 NaN、零质量及 False mask。
所有生成文件应由 v3_cache 写进 work，本模块只读取交付模型。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from math import gcd
from numbers import Integral
from pathlib import Path, PureWindowsPath
from typing import Mapping

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYZER_OUTPUTS = ('observations', 'quality_scores', 'valid_frames')
PITCH_OUTPUTS = ('f0_hz', 'log2_f0_hz', 'voicing_probability',
                 'local_probability_mass', 'voicing_logit', 'valid_frames')
OBSERVATION_NAMES = ('log2_f0_hz', 'voicing', 'egg_contact_quotient',
    'vibrato_rate_hz', 'vibrato_extent_cents',
    *(f'hf_harmonic_db_{i}' for i in range(4)),
    *(f'hf_aperiodic_db_{i}' for i in range(4)),
    *(f'tmri_image_profile_{i}' for i in range(24)),
    *(f'uti_tongue_contour_{i}' for i in range(64)),
    *(f'ema_articulator_xyz_{i}' for i in range(18)))
HF_BANDS_HZ = ((6000, 8000), (8000, 12000), (12000, 16000), (16000, 20000))

# 2026-12-08 对原始标注器的只读核对。运行时不依赖 native 或 v2 的代码。
# 图像描述子与线圈坐标预测不等价于新歌手的真实器官几何或生理标定。
SENSOR_PROVENANCE = {
    'ema': {'source': '../native/articulatory_pipeline/calibration_ema.py',
        'sha256': '7d5287b0c627f0986a364b342f6f263fc572c09d0d2e84ae5a2f0f9aa2c2254f',
        'slots': ['TT', 'TB', 'TD', 'UL', 'LL', 'LI'],
        'coordinates': ['anterior_positive_x', 'superior_positive_y', 'right_convention_z']},
    'tmri': {'source': '../native/articulatory_pipeline/calibration_tmri.py',
        'sha256': 'b7ec2238084d139f70609882cafd0fb24c7094be0555d46b1a407fcb3d34103f',
        'lip_aperture': 0, 'jaw_opening': 2, 'pharynx_upper': 10, 'pharynx_lower': 11},
    'uti': {'source': '../native/articulatory_pipeline/calibration_uti.py',
        'sha256': 'f0e259af7299f6af50a210370d3dad970a62188c5c7c5c85f776b8f4efdf9dc3',
        'shape': [32, 2], 'coordinates': ['anterior_positive_x', 'superior_positive_y']},
    'interpretation': 'audio_predicted_descriptors_relative_trajectory_not_calibrated_anatomy',
}


def positive_int(value, name: str) -> int:
    """拒绝 bool、隐式截断与空网格，防止帧数悄悄改变。"""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f'{name} 必须是正整数')
    return int(value)


def input_path(value: str | Path) -> Path:
    """配置使用相对路径；原始录音允许显式 ../ 只读复用。"""
    path = Path(value)
    if path.is_absolute() or PureWindowsPath(str(value)).drive or path.root:
        raise ValueError(f'路径必须相对 v3 项目根目录：{value}')
    return PROJECT_ROOT / path


def sha256_file(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def canonical_json(value) -> str:
    """绑定与清单均使用确定性的 UTF-8 JSON，不容纳 NaN 伪真值。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True)
class ObservationContract:
    """从交付 metadata 校验出的观测契约，不合并无监督占位头。"""
    metadata: Mapping
    available: np.ndarray
    metadata_sha256: str

    @classmethod
    def from_metadata(cls, metadata: Mapping, *, metadata_sha256: str = ''):
        document = json.loads(canonical_json(metadata))
        obs = document.get('observations', {})
        available = np.asarray(obs.get('available', []))
        counts = np.asarray(obs.get('label_counts', []), dtype=np.float64)
        if (document.get('format') != 'chaosinger.analyzer.export.v1'
                or obs.get('dimension') != 119
                or tuple(obs.get('names', [])) != OBSERVATION_NAMES
                or available.shape != (119,) or available.dtype != np.bool_
                or counts.shape != (119,) or not np.isfinite(counts).all()
                or np.any(counts < 0) or not np.array_equal(available, counts > 0)
                or np.flatnonzero(~available).tolist() != [3, 4]):
            raise ValueError('v3 要求真实 119 维 / 117 有监督 metadata，缺标签维必须为 3/4')
        expected = (('log2_f0_hz', 0, 1), ('voicing', 1, 2),
            ('egg_contact_quotient', 2, 3), ('vibrato_rate_hz', 3, 4),
            ('vibrato_extent_cents', 4, 5), ('hf_harmonic_db', 5, 9),
            ('hf_aperiodic_db', 9, 13), ('tmri_image_profile', 13, 37),
            ('uti_tongue_contour', 37, 101), ('ema_articulator_xyz', 101, 119))
        tasks = tuple((t['name'], t['start'], t['end_exclusive']) for t in obs.get('tasks', []))
        if tasks != expected or tuple(map(tuple, document['source_bandwidth']['hf_bands_hz'])) != HF_BANDS_HZ:
            raise ValueError('观测任务索引或高频频带发生变化，必须显式更新投影定义')
        for task in obs['tasks']:
            a, b = task['start'], task['end_exclusive']
            if (task.get('dimension_names') != list(OBSERVATION_NAMES[a:b])
                    or task.get('available_dimensions') != available[a:b].tolist()):
                raise ValueError('metadata 的任务名称/可用性与全局通道表冲突')
        if obs.get('zero_label_policy') != 'observations=NaN; quality_scores=0':
            raise ValueError('缺标签占位策略不符，不能把未知维填成真实标签')
        available.setflags(write=False)
        return cls(document, available, metadata_sha256 or hashlib.sha256(
            canonical_json(document).encode('utf-8')).hexdigest())

    def mask(self, observations, quality_scores, valid_frames, *, min_quality: float = .25):
        """逐维门控；仅保留有监督且有限的观察，未知原始值保持 NaN。"""
        if not np.isfinite(min_quality) or not 0 <= min_quality <= 1:
            raise ValueError('min_quality 必须落在 [0,1]')
        obs = np.asarray(observations, dtype=np.float64)
        quality = np.asarray(quality_scores, dtype=np.float64)
        valid = np.asarray(valid_frames)
        if obs.ndim != 2 or obs.shape[1] != 119 or quality.shape != obs.shape:
            raise ValueError('观察与质量必须为同形状 [T,119]')
        if valid.dtype != np.bool_ or valid.shape not in ((len(obs),), obs.shape):
            raise ValueError('valid_frames 必须为 bool [T] 或逐维 [T,119]')
        if valid.ndim == 1:
            valid = valid[:, None]
        mask = (valid & self.available & np.isfinite(obs) & np.isfinite(quality)
                & (quality >= min_quality) & (quality > 0) & (quality <= 1 + 1e-6))
        values = np.where(mask, obs, np.nan).astype(np.float32)
        weights = np.where(mask, np.clip(quality, 0, 1), 0).astype(np.float32)
        return values, weights, mask

    def audit(self) -> dict:
        return {'dimension': 119, 'supervised_dimensions': 117,
                'unavailable_indices': [3, 4], 'unavailable_policy': 'NaN_zero_weight_false_mask',
                'names': list(OBSERVATION_NAMES), 'metadata_sha256': self.metadata_sha256,
                'sensor_provenance': SENSOR_PROVENANCE,
                'quality_is_calibrated_probability': False}


def load_observation_contract(metadata_path: str = 'checkpoints/analyzer/analyzer_metadata.json'):
    """默认合同直接来自 v3 内的真实交付文件；不借用旧状态维度。"""
    payload = input_path(metadata_path).read_bytes()
    return ObservationContract.from_metadata(json.loads(payload),
        metadata_sha256=hashlib.sha256(payload).hexdigest())


def resample_waveform(waveform, source_rate: int, target_rate: int) -> np.ndarray:
    """只重采样音频；原始 Nyquist 边界由特征层另行保留，不能凭上采样扩带。"""
    from scipy.signal import resample_poly
    source_rate = positive_int(source_rate, 'sample_rate')
    target_rate = positive_int(target_rate, 'target_rate')
    wave = np.asarray(waveform)
    if wave.ndim != 1 or not len(wave) or not np.issubdtype(wave.dtype, np.floating) or not np.isfinite(wave).all():
        raise ValueError('输入必须是非空、有限的一维浮点单声道录音')
    if source_rate != target_rate:
        divisor = gcd(source_rate, target_rate)
        wave = resample_poly(wave.astype(np.float64), target_rate // divisor, source_rate // divisor)
    return np.ascontiguousarray(wave, dtype=np.float32)


class V3Analyzer:
    """两张冻结图的显式输出白名单；支持有真实上下文的长录音分块。"""

    def __init__(self, analyzer_model='checkpoints/analyzer/analyzer.onnx',
                 pitch_model='checkpoints/analyzer/pitch.onnx', *,
                 analyzer_metadata='checkpoints/analyzer/analyzer_metadata.json',
                 pitch_metadata='checkpoints/analyzer/pitch_metadata.json',
                 cpu_threads: int = 2, chunk_seconds: float = 12., device: str = 'cpu'):
        import onnxruntime as ort
        positive_int(cpu_threads, 'cpu_threads')
        if not np.isfinite(chunk_seconds) or chunk_seconds < .01:
            raise ValueError('chunk_seconds 至少为一个 10 ms 分析帧')
        self.contract = load_observation_contract(str(analyzer_metadata))
        if device not in ('cpu', 'cuda'):
            raise ValueError('双图分析设备只允许 cpu 或 cuda')
        # 保留原图、上下文和 float32，关闭 TF32。按实际大小扩展显存池，
        # 防止长短乐句交替时两张图各自翻倍预留显存，挤占 VR 和 RMVPE。
        providers = ['CPUExecutionProvider']
        if device == 'cuda':
            if 'CUDAExecutionProvider' not in ort.get_available_providers():
                raise RuntimeError('双图分析显式请求 CUDA，运行时缺少 CUDAExecutionProvider')
            providers.insert(0, ('CUDAExecutionProvider', {
                'use_tf32': '0', 'cudnn_conv_algo_search': 'HEURISTIC',
                'arena_extend_strategy': 'kSameAsRequested'}))
        self.sessions = []
        self.binding = {'schema_version': 3, 'runtime': ort.__version__,
                        'providers': ['CPUExecutionProvider'], 'observation_contract': self.contract.audit()}
        self.context_samples = 0
        self.chunk_frames = max(1, round(chunk_seconds * 100))
        options = ort.SessionOptions()
        options.intra_op_num_threads = cpu_threads
        options.inter_op_num_threads = 1
        if device == 'cuda':
            options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.run_options = ort.RunOptions()
        self.run_options.only_execute_path_to_fetches = True
        for role, graph_path, spec_path, names in (
            ('analyzer', analyzer_model, analyzer_metadata, ANALYZER_OUTPUTS),
            ('pitch', pitch_model, pitch_metadata, PITCH_OUTPUTS)):
            meta_bytes = input_path(spec_path).read_bytes()
            meta = json.loads(meta_bytes)
            audio = meta['audio']
            if (meta.get('format') != f'chaosinger.{role}.export.v1'
                    or (audio['sample_rate'], audio['hop_samples'], audio['frame_origin'], audio['frame_count'])
                    != (48000, 480, 'center_at_sample_0', 'floor(N/480)+1')):
                raise ValueError(f'{role} 模型时钟或格式不符')
            graph = input_path(graph_path).resolve()
            if not graph.is_relative_to(PROJECT_ROOT):
                raise ValueError('分析模型必须读取 v3 自己的交付副本')
            payload = graph.read_bytes()
            graph_sha = hashlib.sha256(payload).hexdigest()
            if graph_sha != meta['files'][f'{role}.onnx']['sha256']:
                raise ValueError(f'{role} ONNX 与 metadata SHA256 不一致')
            session = ort.InferenceSession(payload, sess_options=options,
                                           providers=providers)
            if device == 'cuda':
                session.disable_fallback()
                if session.get_providers()[:1] != ['CUDAExecutionProvider']:
                    raise RuntimeError(f'{role} 未成功启用 CUDA，禁止静默回退')
                self.binding['providers'] = session.get_providers()
            if {v.name: v.type for v in session.get_inputs()} != {
                    'waveform': 'tensor(float)', 'sample_lengths': 'tensor(int64)'}:
                raise ValueError(f'{role} ONNX 输入契约不符')
            if not set(names) <= {v.name for v in session.get_outputs()}:
                raise ValueError(f'{role} ONNX 缺少有效输出')
            self.sessions.append((session, names))
            self.context_samples = max(self.context_samples, int(audio['chunk_context_samples_per_side']))
            self.binding[role] = {'graph_sha256': graph_sha,
                'metadata_sha256': hashlib.sha256(meta_bytes).hexdigest()}
        # 分块起点仍落在真实分析 hop 上，不能重置时间轴导致相位错位。
        self.context_samples = ((self.context_samples + 479) // 480) * 480

    def observe(self, waveform, sample_rate: int) -> dict:
        """返回原生 100 Hz observations/quality/valid 与有效 pitch；没有空头键。"""
        wave = resample_waveform(waveform, sample_rate, 48000)
        frames = len(wave) // 480 + 1
        collected = [{name: [] for name in names} for _, names in self.sessions]
        for start in range(0, frames, self.chunk_frames):
            stop = min(frames, start + self.chunk_frames)
            left = max(0, start * 480 - self.context_samples)
            right = min(len(wave), stop * 480 + self.context_samples)
            chunk = np.ascontiguousarray(wave[left:right][None])
            inputs = {'waveform': chunk, 'sample_lengths': np.array([chunk.shape[1]], dtype=np.int64)}
            first = start - left // 480
            for group, (session, names) in zip(collected, self.sessions):
                # 白名单是实际 run 的 fetches；绝不 run(None)，也不消费空输出头。
                outputs = session.run(list(names), inputs, self.run_options)
                for name, value in zip(names, outputs):
                    expected = (1, chunk.shape[1] // 480 + 1) + ((119,) if name in ANALYZER_OUTPUTS[:2] else ())
                    expected_dtype = np.bool_ if name == 'valid_frames' else np.float32
                    if value.shape != expected or value.dtype != expected_dtype:
                        raise ValueError(f'ONNX 输出 {name} 的形状或类型不符')
                    group[name].append(value[0, first:first + stop - start].copy())
        main, pitch = ({name: np.concatenate(parts) for name, parts in group.items()} for group in collected)
        # 即使模型异常返回有限常数，无训练标签维也永远不能升级为真值。
        main['observations'][:, ~self.contract.available] = np.nan
        main['quality_scores'][:, ~self.contract.available] = 0
        return {**main, 'pitch': pitch}
