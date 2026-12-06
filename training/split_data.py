"""拆分训练所需的补充观察和真实录音。原集中特征仍使用正式读取器。"""
from __future__ import annotations

from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import stat

import numpy as np
import soundfile as sf
import torch

from basics.config import project_path
from preprocessing.articulation_store import ARTICULATION_SCHEMA
from preprocessing.periodicity import ARTICULATORY_FIELDS, ARTICULATORY_NAMES, SCHEMA, file_sha256
from preprocessing.prepare_analysis import (_APPLICATION_ID, PeriodicityReader, _db, _identity, _meta,
                                            analysis_identity)
from training.data import PreparedDataset, collate_batch
from utils.audio import resample_audio


# 仅复用词表里的单元音类别，避开双元音和鼻尾。它不产生声乐状态标签。
_STABLE_VOWELS = {'zh': frozenset('a o e i u v E ê'.split()), 'ja': frozenset('a i u e o'.split()),
                  'en': frozenset('aa ae ah ao ax eh ih ix iy uh uw ux'.split())}


def inspect_analysis(config, base, data, *, include_articulation: bool = False) -> dict:
    """预检原容器、清单和代理的绑定，写入严格恢复的数据指纹。"""
    path = base / config.analysis.filename
    before = _identity(path)
    with closing(_db(path, readonly=True)) as db:
        bound = _meta(db, 'binding')
        completed = _meta(db, 'completion')
        expected_counts = {split: data['splits'][split]['records'] for split in ('train', 'valid')}
        if (db.execute('PRAGMA application_id').fetchone() != (_APPLICATION_ID,)
                or _meta(db, 'schema') != SCHEMA or not completed or completed.get('status') != 'ready'
                or completed['phrases'] != expected_counts or bound is None):
            raise ValueError('analysis.data 尚未对当前正式划分封口，请先执行 --append-analysis')
        if bound.get('policy') != asdict(config.analysis):
            raise ValueError('附加观察的阈值或模型配置已变，请按新配置重新追加')
        if any(bound['base'][f'{split}.jsonl']['sha256'] != data['splits'][split]['manifest_sha256']
               for split in ('train', 'valid')):
            raise ValueError('分析容器与当前两份原乐句清单不同')
        # 同名分析器更新后不得继续消费过时的弱监督，即使基础音频仍相同。
        for role, model, metadata in (
                ('analyzer', config.analysis.analyzer_model, config.analysis.analyzer_metadata),
                ('pitch', config.analysis.pitch_model, config.analysis.pitch_metadata)):
            identity = {'graph_sha256': file_sha256(project_path(model, output=True)),
                        'metadata_sha256': file_sha256(project_path(metadata, output=True))}
            if bound.get('graphs', {}).get(role) != identity:
                raise ValueError(f'{role} 分析图或元数据已更新，需对当前二值化目录重新追加观察')
        expected = next(iter(data['containers'].values())) if len(data.get('containers', ())) == 1 else None
        if bound['base']['features.data'] != expected:
            raise ValueError('分析容器与当前基础 .data 文件不同')
        extra = _meta(db, 'articulation_completion')
        extra_binding = _meta(db, 'articulation_binding')
        legacy = _meta(db, 'legacy_analysis_identity')
        if extra is not None and (not isinstance(extra_binding, dict)
                or extra_binding.get('schema') != ARTICULATION_SCHEMA
                or extra_binding.get('graph') != bound['graphs']['analyzer']
                or extra_binding.get('channels') != list(ARTICULATORY_NAMES)
                or extra.get('status') != 'ready' or extra.get('schema') != ARTICULATION_SCHEMA
                or extra.get('frames') != completed['frames'] or extra.get('phrases') != expected_counts):
            raise ValueError('构音观察与分析图、原乐句或时间轴绑定不符')
        if include_articulation and extra is None:
            raise ValueError('当前配置需要构音观察，请先执行 --append-analysis')
        if legacy is not None and (extra is None or set(legacy) != {
                'sha256', 'bytes', 'schema', 'phrase_digests_sha256'} or legacy['schema'] != SCHEMA
                or legacy['phrase_digests_sha256'] != completed['phrase_digests_sha256']):
            raise ValueError('旧分析身份与保留的原载荷不符')
    physical = analysis_identity(path, before, completed)
    # 只有明确消费构音的任务才绑定新载荷。旧检查点严格恢复时核对不变的原观察身份。
    result = legacy or physical
    if include_articulation:
        result = {**result, 'articulation': {'schema': ARTICULATION_SCHEMA,
                  'phrase_digests_sha256': extra['phrase_digests_sha256'], 'container_sha256': physical['sha256']}}
    return result


@contextmanager
def _bound_audio_file(path, signature):
    """验证实际打开的描述符和路径均对应已核验的普通文件。"""
    def check(handle):
        info = os.fstat(handle.fileno())
        actual = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        # Windows 的 fstat 可能不给出与 lstat 相同的 ctime，例如本机 exFAT。
        # 句柄仍须匹配文件号、设备、长度和 mtime，路径仍核对完整五元组。
        descriptor_fields = 4 if os.name == 'nt' else 5
        if (not stat.S_ISREG(info.st_mode) or actual[:descriptor_fields] != signature[:descriptor_fields]
                or _identity(path) != signature):
            raise ValueError('SHA 核验后的录音文件身份已变化')

    with path.open('rb') as handle:
        check(handle)
        yield handle
        check(handle)


class RelocatedWaveforms:
    """从已认证的分析库读取录音摘要，只在本次缓存构建内记住新机器的 stat。"""

    def __init__(self, analysis_identity):
        self.analysis_identity = analysis_identity
        self.verified = {}

    def signature(self, uid, audio, path, expected_sha, geometry):
        if (not isinstance(expected_sha, str) or len(expected_sha) != 64
                or any(char not in '0123456789abcdef' for char in expected_sha)
                or any(type(value) is not int or value < 1 for value in geometry)):
            raise ValueError(f'原分析库缺少可信的录音 SHA-256 或采样几何：{uid}')
        signature = _identity(path)
        evidence = (audio, path, expected_sha, geometry, signature)
        if uid in self.verified:
            if self.verified[uid] != evidence:
                raise ValueError(f'同一录音 UID 的版本、路径或几何在准备期间变化：{uid}')
            return signature
        # 以同一描述符依次读取完整原字节和采样几何。重复乐句沿用已核验身份。
        with _bound_audio_file(path, signature) as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != expected_sha:
                raise ValueError(f'跨机录音的 SHA-256 与原分析库不同：{uid}')
            handle.seek(0)
            info = sf.info(handle)
            if (info.samplerate, info.channels, info.frames) != geometry:
                raise ValueError(f'跨机录音的采样几何与原分析库不同：{uid}')
        self.verified[uid] = evidence
        return signature

    def check_unchanged(self):
        for uid, (_, path, _, _, signature) in self.verified.items():
            if _identity(path) != signature:
                raise ValueError(f'发布前发现已验 SHA-256 的录音发生变化：{uid}')


class SplitDataset(PreparedDataset):
    """按训练职责添加观察。每个 DataLoader 进程持有自己的 SQLite 只读句柄。"""

    def __init__(self, manifest_path, config, *, relocated_waveforms=None):
        self.task = config.task
        self.relocated_waveforms = relocated_waveforms
        self.with_articulation = self.task == 'variance' and config.loss.articulation_direction > 0.
        self.analysis_path = Path(config.training.prepared_dir) / config.analysis.filename
        self.with_waveform = self.task == 'acoustic' and config.loss.waveform > 0.
        self.with_cached_conditions = (self.task == 'acoustic'
            and config.training.acoustic_condition_mode in ('cached', 'embedded'))
        self.analysis_identity = _identity(project_path(self.analysis_path, output=True)) if (
            self.task == 'variance' or (self.with_waveform and not self.with_cached_conditions)) else None
        if relocated_waveforms is not None and self.analysis_identity != relocated_waveforms.analysis_identity:
            raise ValueError('波形读取必须使用本次已经过完整 SHA-256 核验的分析库')
        self.analysis = None
        self.analysis_pid = None
        self.cache = None
        self.cache_pid = None
        # 仅 VAR 显式开启的离线状态锚。reader 在 Dataset 初始化时验整库绑定，
        # spawn 只传普通元数据；worker 按 PID 懒开自己的 HDF5 只读句柄。
        self.variance_anchor = None
        self.audio_rate = config.audio['sample_rate']
        self.hop = config.audio['hop_size']
        super().__init__(manifest_path)
        if self.task == 'variance' and getattr(config.loss, 'variance_state_anchor', 0.) > 0.:
            from training.variance_state_anchor import open_variance_state_anchor
            self.variance_anchor = open_variance_state_anchor(config)
        if self.with_cached_conditions:
            from training.acoustic_cache import open_training_cache
            self.cache = open_training_cache(config)
            self.cache_pid = os.getpid()
            self.cache_path = self.cache.path
            self.cache_identity = self.cache.identity
            self.cache_binding = self.cache.binding
            self.cache_region = self.cache.region
            # worker 只重开自身 HDF5 句柄；不会在每个微批或每个 worker 重建教师。
            self.cache_records = self.cache.records

    def __getstate__(self):
        return {**self.__dict__, 'analysis': None, 'analysis_pid': None, 'cache': None, 'cache_pid': None}

    def _cache_reader(self):
        from training.acoustic_cache import AcousticCacheReader, _identity as cache_identity
        if cache_identity(self.cache_path) != self.cache_identity:
            raise ValueError('离线缓存在训练期间被替换，请重新启动以核验绑定')
        if self.cache is None or self.cache_pid != os.getpid():
            if self.cache is not None:
                self.cache.close()
            # 此处保留完整缓存数量，不能拿当前单个 split 冒充全库覆盖。
            self.cache = AcousticCacheReader(self.cache_path, self.cache_binding, self.cache_records,
                                              verify_index=False, region=self.cache_region)
            self.cache_pid = os.getpid()
        return self.cache

    def _reader(self):
        path = project_path(self.analysis_path, output=True)
        if _identity(path) != self.analysis_identity:
            raise ValueError('当前分析容器与训练数据快照身份不符')
        if self.analysis is None or self.analysis_pid != os.getpid():
            # Windows spawn 无句柄。Linux fork 继承的连接也不用于任何查询。
            self.analysis = PeriodicityReader(path)
            self.analysis_pid = os.getpid()
        return self.analysis

    @staticmethod
    @lru_cache(maxsize=4)
    def _load_wave(path, expected_signature, expected_geometry, target_rate, verify_descriptor=False):
        if _identity(path) != expected_signature:
            raise ValueError('录音在分析之后被替换，需重新准备该批数据')
        source = _bound_audio_file(path, expected_signature) if verify_descriptor else nullcontext(path)
        with source as stream:
            samples, source_rate = sf.read(stream, dtype='float32', always_2d=True)
        if _identity(path) != expected_signature or (source_rate, samples.shape[1], len(samples)) != expected_geometry:
            raise ValueError('录音版本或几何与分析工件不一致')
        mono = samples[:, 0] if samples.shape[1] == 1 else samples.mean(axis=1, dtype=np.float64).astype(np.float32)
        return resample_audio(mono, source_rate, target_rate)

    @staticmethod
    def _read_wave_range(path, expected_signature, expected_geometry, target_rate, start, stop, source_samples,
                         *, verify_descriptor=False):
        """同采样率直接 seek/read 乐句；重采样保留整段滤波后切片的原边界语义。"""
        if (type(start) is not int or type(stop) is not int or start < 0 or stop <= start
                or stop > source_samples or _identity(path) != expected_signature):
            raise ValueError('真实录音的样本范围或文件身份不符')
        source_rate, channels, samples = expected_geometry
        if source_rate != target_rate:
            whole = SplitDataset._load_wave(path, expected_signature, expected_geometry, target_rate,
                                            verify_descriptor)
            if len(whole) != source_samples:
                raise ValueError('重采样后的真实录音长度与原乐句时间轴不符')
            return whole[start:stop].copy()
        # 不改变多声道的 float64 求均值与 float32 落盘方式，保证与原全段读取逐位一致。
        source = _bound_audio_file(path, expected_signature) if verify_descriptor else nullcontext(path)
        with source as stream, sf.SoundFile(stream, mode='r') as handle:
            if (handle.samplerate, handle.channels, handle.frames) != expected_geometry or samples != source_samples:
                raise ValueError('原录音几何与分析快照不一致')
            handle.seek(start)
            segment = handle.read(stop - start, dtype='float32', always_2d=True)
        if _identity(path) != expected_signature or len(segment) != stop - start:
            raise ValueError('读取乐句期间原录音被替换或提前结束')
        return (segment[:, 0].copy() if channels == 1 else
                segment.mean(axis=1, dtype=np.float64).astype(np.float32))

    def __getitem__(self, index):
        item = super().__getitem__(index)
        row = item['manifest_record']
        if self.task == 'variance':
            values = self._reader().read(row, articulation=self.with_articulation)
            item.update({f'analysis_{name}': torch.from_numpy(value.copy()) for name, value in values.items()})
            if self.with_articulation:
                vowels = _STABLE_VOWELS.get(row['language'], ())
                eligible = torch.tensor([False, *(phone in vowels for phone in row['phones'])])
                item['analysis_stable_vowel'] = eligible[item['mel2ph']]
        if self.with_cached_conditions:
            values = self._cache_reader().read(row)
            for name, value in values.items():
                item['waveform' if name == 'waveform' else f'cached_{name}'] = torch.from_numpy(value.copy())
        elif self.with_waveform:
            segment = row['metadata']['segment']
            source_uid = segment['source_uid']
            source = self._reader().db.execute('''SELECT source_signature, source_sha, source_rate, source_channels,
                source_samples FROM recordings WHERE uid=?''', (source_uid,)).fetchone()
            if source is None:
                raise ValueError('真实波形缺少对应分析录音签名')
            source_path = project_path(row['audio'])
            geometry = tuple(source[2:])
            relocated = self.relocated_waveforms
            if relocated is None:
                signature = tuple(json.loads(source[0]))
                if _identity(source_path) != signature:
                    raise ValueError(f'原录音与分析快照不符：{row["uid"]}')
            else:
                signature = relocated.signature(source_uid, row['audio'], source_path, source[1], geometry)
            start = segment['start_sample']
            stop = start + row['num_frames'] * self.hop
            if stop > segment['end_sample']:
                raise ValueError('真实录音的乐句样本范围不符')
            item['waveform'] = torch.from_numpy(self._read_wave_range(source_path, signature,
                geometry, self.audio_rate, start, stop, segment['source_num_samples'],
                verify_descriptor=relocated is not None))
        if self.variance_anchor is not None:
            item.update(self.variance_anchor.item_fields(row, frame_mask=item['frame_mask']))
        return item

    def close(self):
        try:
            if self.variance_anchor is not None:
                self.variance_anchor.close()
                self.variance_anchor = None
        finally:
            try:
                if self.analysis is not None:
                    self.analysis.close()
                    self.analysis = None
            finally:
                try:
                    if self.cache is not None:
                        self.cache.close()
                        self.cache = None
                finally:
                    super().close()


def collate_split_batch(items):
    batch = collate_batch(items)
    contracts = [item.get('registration_control') for item in items]
    if any(contract is not None for contract in contracts):
        if any(contract != contracts[0] for contract in contracts):
            raise ValueError('同批次不能混合不同声区合同的状态锚')
        batch['registration_control'] = contracts[0]
    from training.acoustic_cache import CACHED_FIELDS
    for name in ('analysis_scores', 'analysis_masks', 'analysis_acoustic', 'analysis_acoustic_valid',
                 'analysis_acoustic_quality', 'analysis_stable_vowel', 'waveform',
                 'variance_state_anchor', 'variance_state_anchor_mask',
                 *CACHED_FIELDS,
                 *(f'analysis_{field}' for field in ARTICULATORY_FIELDS)):
        present = [name in item for item in items]
        if not any(present):
            continue
        if not all(present):
            raise ValueError(f'同一批次不能混用不同的附加数据契约：{name}')
        first = items[0][name]
        maximum = max(len(item[name]) for item in items)
        result = first.new_zeros((len(items), maximum, *first.shape[1:]))
        for i, item in enumerate(items):
            if (item[name].dtype != first.dtype or item[name].device != first.device
                    or item[name].shape[1:] != first.shape[1:]):
                raise ValueError(f'同一批次的附加张量形状、类型或设备不同：{name}')
            result[i, :len(item[name])] = item[name]
        batch[name] = result
    if 'variance_state_anchor' in batch:
        from basics.controls import STATE_DIM
        anchor = batch['variance_state_anchor']
        if (anchor.dtype != torch.float32 or anchor.requires_grad
                or anchor.shape != (*batch['frame_mask'].shape, STATE_DIM)):
            raise ValueError('状态锚批必须为无梯度 float32[B,T,19]，帧长沿用原正式批次')
        mask = batch.get('variance_state_anchor_mask', batch['frame_mask'])
        if mask.dtype != torch.bool or not torch.equal(mask, batch['frame_mask']):
            raise ValueError('状态锚批 mask 与原正式批次不符')
        batch['variance_state_anchor_mask'] = mask
    return batch


def teacher_conditions(model, batch, variance, step):
    """返回渲染 F0/清浊、唱法状态、可选连续声学特征和原录音比例。"""
    f0, voiced, state = model.conditions_from_recording(batch)
    cfg = model.config.training
    if variance is None:
        return f0, voiced, state, None, 1.
    actual_revision = getattr(variance, 'registration_control_revision',
        getattr(getattr(getattr(variance, 'config', None), 'model', None), 'registration_control_revision', None))
    if actual_revision != model.config.model.registration_control_revision:
        raise ValueError('Variance teacher与Acoustic的声区合同不兼容，禁止将旧simplex当作独立强度')
    with torch.no_grad():
        estimated = variance.predict(batch)
    fraction = min(1., max(0., (step - cfg.teacher_hold_steps) / cfg.teacher_decay_steps))
    observed = cfg.teacher_min_ratio + (1. - cfg.teacher_min_ratio) * .5 * (1. + math.cos(fraction * math.pi))
    if observed == 1.:
        # 只读 Variance 的状态；原 F0 和清浊逐位保留，包括清辅音。
        return f0, voiced, estimated['state'], None, observed
    if observed == 0.:
        # 选配完全过渡时，最后一帧起直接消费已校定的真实推理路径。
        return estimated['f0'], estimated['voiced'], estimated['state'], None, observed
    if getattr(cfg, 'teacher_sampling_revision', 0) in (1, 2):
        # 两个实验版本只在v5的过渡区间启用；0/1比例已在上方逐值返回。
        if model.config.loss.objective_version != 5:
            raise ValueError(f'整句教师端点抽样revision={cfg.teacher_sampling_revision}仅支持Acoustic objective_version=5')
        from training.condition_endpoints import select_condition_endpoints
        if cfg.teacher_sampling_revision == 1:
            # 版本1原有整句F0/UV端点逻辑逐值保留。
            selected_f0, selected_voice, _ = select_condition_endpoints(
                f0, voiced, estimated['f0'], estimated['voiced'], observed=observed,
                seed=cfg.seed, step=step)
            features = model.conditioning_features(selected_f0, selected_voice)
            return selected_f0, selected_voice, estimated['state'], features, observed
        # 版本2先原样重放旧v5混合，再只替换共同有声帧的音高。
        # 公式隔离在版本分支内，旧0/1及缺省路径的运算顺序、梯度和随机流不变。
        predicted_score = (estimated['voiced_logits'] - variance.voicing_logit_threshold).sigmoid()
        planned_voice = predicted_score.masked_fill(batch['note_rest'], 0.)
        soft_voice = observed * voiced.float() + (1. - observed) * planned_voice
        mixed_voice = (soft_voice >= .5) & batch['frame_mask']
        both_voiced = voiced & estimated['voiced']
        blend = torch.exp2(torch.lerp(estimated['f0_continuous'].clamp_min(1.).log2(), f0.clamp_min(1.).log2(), observed))
        only_one = torch.where(voiced, f0, estimated['f0_continuous'])
        mixed_f0 = torch.where(mixed_voice, torch.where(both_voiced, blend, only_one), 0.)
        recorded_features = model.conditioning_features(f0, voiced)
        predicted_features = model.conditioning_features(estimated['f0'], estimated['voiced'])
        features = torch.lerp(predicted_features, recorded_features, observed)
        # 复用独立CPU Generator的整句同概率掩码，不修改主CPU/CUDA RNG。
        selected_f0, selected_voice, _ = select_condition_endpoints(
            f0, voiced, estimated['f0'], estimated['voiced'], observed=observed,
            seed=cfg.seed, step=step)
        # 保留原混合清浊门控，脏休止/不一致标记也不能向原清音帧注入非零F0。
        replace = voiced & estimated['voiced'] & batch['frame_mask'] & mixed_voice
        endpoint_features = model.conditioning_features(selected_f0, selected_voice)
        mixed_f0 = torch.where(replace, selected_f0, mixed_f0)
        features = torch.where(replace[..., None], endpoint_features, features)
        # 所有帧UV和teacher state保持旧v5值，非共同有声帧的F0/features也保持旧值。
        return mixed_f0, mixed_voice, estimated['state'], features, observed
    # 把 Variance 实际使用的清浊判定点移到混合的 0.5，再逐步引入其分数。
    # 直接使用未平移的 sigmoid 会令训练和导出在阈值附近分歧。
    predicted_score = (estimated['voiced_logits'] - variance.voicing_logit_threshold).sigmoid()
    planned_voice = predicted_score.masked_fill(batch['note_rest'], 0.)
    soft_voice = observed * voiced.float() + (1. - observed) * planned_voice
    mixed_voice = (soft_voice >= .5) & batch['frame_mask']
    both_voiced = voiced & estimated['voiced']
    blend = torch.exp2(torch.lerp(estimated['f0_continuous'].clamp_min(1.).log2(), f0.clamp_min(1.).log2(), observed))
    only_one = torch.where(voiced, f0, estimated['f0_continuous'])
    mixed_f0 = torch.where(mixed_voice, torch.where(both_voiced, blend, only_one), 0.)
    features = None
    if model.config.loss.objective_version == 5:
        # 在同一个对数音高/清浊坐标系中连接录音和部署端点。共同有声时等价于 Hz 几何插值；
        # 各自判断不同的帧逐渐增加或减少音高贡献，避免只因跨过清浊阈值就整帧跳变。
        recorded_features = model.conditioning_features(f0, voiced)
        predicted_features = model.conditioning_features(estimated['f0'], estimated['voiced'])
        features = torch.lerp(predicted_features, recorded_features, observed)
    return mixed_f0, mixed_voice, estimated['state'], features, observed
