"""v3 冻结清单、真实标签掩码及可恢复整句帧预算采样器。

读取器逐项验 SHA，训练端不猜词表、不读旧缓存，也不把未知标签补成真值。
采样游标只在成功反向后提交，DataLoader 预取与重新构造都不能提前消费游标。
"""
from __future__ import annotations

from copy import deepcopy
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from basics.config import project_path
from basics.contract import STATE_INDEX
from preprocessing.v3_cache import FrozenFeatureReader, validate_tables
from preprocessing.dataset_registry import validate_sample_identity, validate_stage
from utils.checkpoint import stable_hash
from training.context import ContextSettings, prepend_context, readonly_target
from training.duration_score import load_duration_scores


class V3Dataset(Dataset):
    """训练和验证共享同一个冻结 reader，完整 ID 表必须与各自清单一致。"""

    def __init__(self, manifest_path, *, split='train', tables=None, reader=None,
                 stage='pretrain', target_speakers=None, config=None):
        if split not in ('train', 'valid', 'test'):
            raise ValueError('数据划分只能为 train/valid/test')
        self.manifest_path = str(manifest_path)
        # 正式配置由主入口提供；旧 Config/内存 fixture 缺字段时保持逐次审计兼容。
        training = getattr(config, 'training', None)
        has_verify_mode = training is not None and hasattr(training, 'cache_verify_mode')
        verify_mode = getattr(training, 'cache_verify_mode', 'every_read')
        if not isinstance(verify_mode, str) or verify_mode not in ('once', 'every_read'):
            raise ValueError('training.cache_verify_mode 只接受 once 或 every_read')
        self.reader = reader if reader is not None else FrozenFeatureReader(
            manifest_path, verify=False, verify_mode=verify_mode)
        # train/valid 可共享 reader；只配置真实冻结读取器，不要求内存替身实现资源接口。
        if isinstance(self.reader, FrozenFeatureReader) and has_verify_mode:
            self.reader.verify_mode = verify_mode
        if self.reader.path != project_path(manifest_path):
            raise ValueError('冻结 reader 与指定 manifest 路径不同')
        self.manifest = self.reader.manifest
        if self.manifest.get('complete') is not True:
            raise ValueError('训练缓存尚未完整封口')
        own_tables = validate_tables(self.manifest.get('tables'))
        if tables is not None and validate_tables(tables) != own_tables:
            raise ValueError('训练/验证完整 ID 表不一致，不能用调用方的表覆盖清单')
        self.tables = deepcopy(own_tables)
        validate_stage(stage)
        if self.manifest.get('dataset_stage') != stage:
            raise ValueError('manifest.dataset_stage 与训练阶段不符，拒绝跨阶段混入缓存')
        self.stage = stage
        selected = tuple(sorted(target_speakers or []))
        if len(set(selected)) != len(selected) or any(name not in self.tables['speakers'] for name in selected):
            raise ValueError('目标歌手重复或不属于缓存完整身份表')
        if selected and stage != 'finetune':
            raise ValueError('歌手子集筛选仅用于 finetune')
        selected_ids = {self.tables['speakers'][name] for name in selected}
        candidates = []
        for item in self.reader.entries:
            validate_sample_identity(item, dataset_stage=stage)
            if item['split'] != split:
                continue
            if stage == 'finetune' and (item['label_mode'] != 'full_label' or item['quality_tier'] == 'low'):
                raise ValueError('精调缓存只能包含显式 full_label 且非 low 质量的许可来源')
            if selected and int(self.reader[item['uid']]['speaker_id']) not in selected_ids:
                continue
            candidates.append(item)
        self.entries = tuple(sorted(candidates, key=lambda item: item['uid']))
        if not self.entries:
            raise ValueError(f'v3 缓存筛选后缺少 {stage}/{split} 样本；禁止空集或混入其它阶段')
        self.duration_scores = load_duration_scores(self.entries, self.tables.get('dictionary_sha256'))
        self.lengths = tuple(item['num_frames'] for item in self.entries)
        self.split, self.epoch = split, 0
        # 验证/测试集始终保持独立单句；配置缺省只用于旧调用方的无增强读取。
        self.context = ContextSettings.from_config(config) if config is not None and split == 'train' else None
        self._by_uid = {entry['uid']: index for index, entry in enumerate(self.entries)}
        self._groups, self._group_keys, self._neighbor_gap_limits = {}, [], []
        if self.context is not None and self.context.prob_zero < 1.:
            if type(self.tables['vocabulary'].get('SP')) is not int or self.tables['vocabulary']['SP'] < 1:
                raise ValueError('训练前窗必须使用完整词表中的全局 SP，禁止退回 language:SP')
            for index, entry in enumerate(self.entries):
                # 新清单 O(1) 读取身份；旧清单只在建池时逐条读取一次，不在每步扫描。
                speaker, language = entry.get('speaker_id'), entry.get('language_id')
                if speaker is None or language is None:
                    arrays = self.reader[entry['uid']]
                    if speaker is None:
                        speaker = int(arrays['speaker_id'])
                    if language is None:
                        language = int(arrays['language_id'])
                if type(speaker) is not int or speaker not in self.tables['speakers'].values():
                    raise ValueError('前窗清单 speaker_id 不属于冻结身份表')
                if type(language) is not int or language not in self.tables['languages'].values():
                    raise ValueError('前窗清单 language_id 不属于冻结语言表')
                # language_id 是句级条件；同音色跨语种也不能共享目标句的语言嵌入。
                key = (speaker, entry['dataset_name'], language)
                source_record = entry.get('source_record') or {}
                gap_limit = source_record.get('neighbor_max_gap_seconds',
                    config.analysis.neighbor_max_gap_seconds)
                if type(gap_limit) not in (int, float) or not np.isfinite(gap_limit) or gap_limit < 0.:
                    raise ValueError('source_record.neighbor_max_gap_seconds 必须为有限非负秒数')
                # 优先服从预处理记录的局部上限；旧清单缺字段时读取配置，禁止另设三秒阈值。
                self._neighbor_gap_limits.append(float(gap_limit))
                self._group_keys.append(key)
                self._groups.setdefault(key, []).append(index)
        self._pool_positions = {index: position for pool in self._groups.values()
                                for position, index in enumerate(pool)}
        overhead = self.context.max_prefix_frames if self.context is not None else 0
        self.budget_lengths = tuple(length + overhead for length in self.lengths)
        self.sampling_weights = None
        if split == 'train' and getattr(training, 'dynamic_range_oversample', False):
            # 只读已有物理标签；不开启时不增加任何缓存读取或改变旧随机计划。
            sample_rate, hop = config.audio['sample_rate'], config.audio['hop_size']
            self.sampling_weights = tuple(dynamic_range_sample_weight(self.reader[item['uid']],
                sample_rate=sample_rate, hop=hop, maximum=training.dynamic_range_oversample_max)
                for item in self.entries)
        self.identity = stable_hash({'binding': self.manifest['binding_sha256'], 'split': split,
            'stage': stage, 'target_speakers': selected,
            # 拓扑改变会改变增强语义，即使特征块 SHA 不变也必须使严格恢复失效。
            'items': [(entry['uid'], entry['sha256'],
                {name: entry.get(name) for name in ('prev_uid', 'speaker_id', 'language_id', 'dataset_name',
                    'source_audio', 'source_start_s', 'source_end_s')}) for entry in self.entries],
            'neighbor_gap_limits': self._neighbor_gap_limits,
            'dynamic_range_sampling_weights': self.sampling_weights,
            'context': None if self.context is None else self.context.identity(), 'tables': self.tables})

    def __len__(self):
        return len(self.entries)

    def close(self):
        """由训练生命周期显式释放共享 reader；重复调用安全，内存 fixture 无须实现。"""
        close = getattr(self.reader, 'close', None)
        if callable(close):
            close()

    def set_epoch(self, epoch):
        """设置直接访问时的默认 epoch；正式多 worker 使用索引携带的轮次。"""
        if type(epoch) is not int or epoch < 0:
            raise ValueError('context epoch 必须为非负整数')
        self.epoch = epoch

    def __getitem__(self, index):
        # 正式 loader 把 epoch 随索引发送给 worker；绝不依赖 parent 中可变 epoch。
        epoch = self.epoch
        if isinstance(index, tuple) and len(index) == 2:
            epoch, index = index
        if type(epoch) is not int or epoch < 0:
            raise IndexError('训练索引携带的 epoch 必须为非负整数')
        if type(index) is not int or not 0 <= index < len(self.entries):
            raise IndexError('训练样本索引越界')
        target = self._read_item(index)
        settings = self.context
        if settings is None or settings.prob_zero == 1.:
            return readonly_target(target)
        rng = settings.generator(epoch, index)
        if rng.random() < settings.prob_zero:
            return readonly_target(target)
        entry = self.entries[index]
        key = self._group_keys[index]
        pool = self._groups[key]
        # 不创建 O(N^2) 的逐样本候选列表；抽到自己的位置时直接跳过。
        own = self._pool_positions[index]
        previous = self._by_uid.get(entry.get('prev_uid'))
        neighbor = (previous is not None and previous != index
            and self._group_keys[previous] == key)
        if neighbor:
            source = self.entries[previous]
            # 清单来源不完整或不连续时不能冒充紧邻前句；仍可走同音色随机池。
            start, end = entry.get('source_start_s'), source.get('source_end_s')
            neighbor = (bool(entry.get('source_audio')) and source.get('source_audio') == entry['source_audio']
                and type(start) in (int, float) and type(end) in (int, float)
                and np.isfinite(start) and np.isfinite(end)
                and 0. <= start - end <= self._neighbor_gap_limits[index])
        use_neighbor = neighbor and rng.random() < settings.neighbor_prob
        if not use_neighbor:
            if len(pool) < 2:
                return readonly_target(target)
            selected = rng.randrange(len(pool) - 1)
            previous = pool[selected + (selected >= own)]
        minimum = settings.neighbor_min_seconds if use_neighbor else settings.min_seconds
        # 显式配置更短前窗时仍不越过帧预算上界；正式默认邻句取 2~4 秒。
        minimum = min(minimum, settings.max_seconds)
        frames = max(1, round(rng.uniform(minimum, settings.max_seconds)
                              * settings.sample_rate / settings.hop_size))
        gap = max(1, round(rng.uniform(settings.sp_min_seconds, settings.sp_max_seconds)
                           * settings.sample_rate / settings.hop_size))
        prefix = self._read_item(previous)
        result = prepend_context(target, prefix, frames=frames, sp_frames=gap,
            sp_token_id=self.tables['vocabulary']['SP'], hop_size=settings.hop_size,
            sample_rate=settings.sample_rate)
        if result['frame_mask'].shape[0] > self.budget_lengths[index]:
            raise RuntimeError('实际前窗超过采样器预算，拒绝隐式超额装箱')
        return result

    def _read_item(self, index):
        """读取未增强的原句，禁止递归读取前句造成多级前窗或指数 I/O。"""
        entry = self.entries[index]
        arrays = self.reader[entry['uid']]
        for name in ('speaker_id', 'language_id'):
            if name in entry and int(arrays[name]) != entry[name]:
                raise ValueError(f'清单 {name} 与真实特征身份不一致')
        if self.context is not None:
            for name in ('sample_rate', 'hop_size'):
                expected = getattr(self.context, name)
                if name in arrays and int(arrays[name]) != expected:
                    raise ValueError('前窗音频网格与训练配置不一致：' + name)
        required = ('tokens', 'mel2ph', 'speaker_id', 'language_id', 'frame_mask', 'note_midi',
                    'note_rest', 'note_phase', 'phone_phase', 'note_duration', 'token_durations',
                    'mel', 'f0', 'voiced', 'macro_env', 'waveform', 'oral_polarity',
                    'physical_targets', 'physical_weights', 'oral_polarity_mask', 'macro_mask')
        missing = set(required) - arrays.keys()
        if missing:
            raise ValueError(f'样本 {entry["uid"]} 缺少正式训练字段：{sorted(missing)}')
        # 原始音符 ID 和各条测量 mask 必须穿过 collate，不能因 padding 或断句丢失。
        optional = ('note_id', 'token_mask', 'phone_mask', 'note_mask', 'audio_frame_mask',
                    'f0_mask', 'voiced_mask', 'macro_mask', 'macro_weight', 'oral_polarity_mask',
                    'oral_polarity_weight', 'sample_rate', 'hop_size')
        names = set(required) | (set(optional) & arrays.keys())
        result = {name: torch.from_numpy(np.array(arrays[name], copy=True)) for name in names
                  if name not in ('physical_targets', 'physical_weights')}
        if self.duration_scores:
            score = self.duration_scores[entry['uid']]
            if len(score) != len(result['tokens']):
                raise ValueError('DUR 乐谱与实际音素轴不同：' + entry['uid'])
            result['duration_score'] = torch.from_numpy(score.copy())
        state = torch.from_numpy(np.array(arrays['physical_targets'], copy=True))
        result.update(state=state, state_target=state.clone(),
            state_weight=torch.from_numpy(np.array(arrays['physical_weights'], copy=True)), uid=entry['uid'])
        # schema3 基础合同允许仅保存 mask；有质量权重时保留真实连续权重。
        if 'oral_polarity_weight' not in result:
            result['oral_polarity_weight'] = result['oral_polarity_mask'].float()
        if 'macro_weight' not in result:
            result['macro_weight'] = result['macro_mask'].float()
        return result


def collate_v3(items):
    """只对时轴 padding 填零；标签、权重及音频有效性保持独立，禁止广播修补。"""
    if not items or any(set(item) != set(items[0]) for item in items):
        raise ValueError('批次不能为空，且所有样本必须使用同一字段集合')
    result = {}
    for key in sorted(items[0]):
        values = [item[key] for item in items]
        if key == 'uid':
            result[key] = values
            continue
        if any(not isinstance(value, torch.Tensor) for value in values):
            raise ValueError(f'训练字段 {key} 必须为 Tensor')
        if any(value.dtype != values[0].dtype or value.shape[1:] != values[0].shape[1:]
               or value.ndim != values[0].ndim for value in values):
            raise ValueError(f'训练字段 {key} 的类型或通道形状不同')
        if values[0].ndim == 0:
            result[key] = torch.stack(values)
        else:
            largest = max(value.shape[0] for value in values)
            output = values[0].new_zeros((len(values), largest, *values[0].shape[1:]))
            for index, value in enumerate(values):
                output[index, :value.shape[0]] = value
            result[key] = output
    return result


def dynamic_range_sample_weight(arrays, *, sample_rate=44100, hop=512, maximum=2.):
    """H：使用缓存有效有声 RMS 的 p90-p10 动态与原句长度作温和补偿。

    12 秒以下不加权；10 dB 以内的平稳句保持 1，20 dB/24 秒达到配置上限。
    这是采样规则而非物理真值，不改变特征、标签、目标波形或说话人身份。
    """
    if type(maximum) not in (int, float) or not np.isfinite(maximum) or not 1. <= maximum <= 2.:
        raise ValueError('H 动态采样上限必须为[1,2]内有限数')
    index = STATE_INDEX['dyn_log_rms']
    labels, quality = arrays['physical_targets'], arrays['physical_weights']
    valid = np.asarray(arrays['frame_mask'], dtype=bool) & np.asarray(arrays['voiced'], dtype=bool)
    valid &= np.asarray(arrays.get('audio_frame_mask', arrays['frame_mask']), dtype=bool)
    # 清浊未知帧不参与有声 RMS 分位数。旧内存夹具无独立清浊掩码时沿用帧掩码。
    valid &= np.asarray(arrays.get('voiced_mask', arrays['frame_mask']), dtype=bool)
    valid &= np.asarray(quality[:, index]) > 0
    seconds = float(np.asarray(arrays['frame_mask'], dtype=bool).sum()) * hop / sample_rate
    values = np.asarray(labels[:, index])[valid]
    if not np.isfinite(values).all():
        raise ValueError('H 有效动态标签含 NaN/Inf')
    if seconds < 12. or values.size < 2:
        return 1.
    # dyn_log_rms 由[-14,2]线性映射至[-1,1]；还原自然对数后转为幅度dB。
    db = (values.astype(np.float64) * 8. - 6.) * (20. / np.log(10.))
    dynamic = float(np.percentile(db, 90) - np.percentile(db, 10))
    return 1. + (float(maximum) - 1.) * float(np.clip((dynamic - 10.) / 10., 0., 1.)) * min(1., seconds / 24.)


class FrameBatchSampler:
    """按 B*max(T) 预算分配完整乐句，所有 rank 每个 epoch 的批次数相同。"""

    def __init__(self, lengths, max_frames, max_size, seed, *, rank=0, world_size=1, epoch_indices=False, weights=None):
        if type(epoch_indices) is not bool:
            raise ValueError('epoch_indices 必须为 bool')
        self.epoch_indices = epoch_indices
        integers = (max_frames, max_size, seed, rank, world_size)
        if (any(type(value) is not int for value in integers) or not lengths or max_frames < 1
                or max_size < 1 or seed < 0 or world_size < 1 or not 0 <= rank < world_size
                or any(type(length) is not int or not 1 <= length <= max_frames for length in lengths)):
            raise ValueError('帧预算、整句长度、随机种子或分布式 rank 无效')
        self.lengths, self.max_frames, self.max_size = tuple(lengths), max_frames, max_size
        if weights is not None and (len(weights) != len(lengths) or any(
                type(value) not in (int, float) or not np.isfinite(value) or not 1. <= value <= 2.
                for value in weights)):
            raise ValueError('H 采样权重必须逐句对应且为[1,2]内有限数')
        self.weights = None if weights is None else tuple(float(value) for value in weights)
        self.seed, self.rank, self.world_size = seed, rank, world_size
        self.epoch = self.cursor = self.consumed_batches = self.epoch_start_batches = 0
        self._plan()

    def _plan(self):
        order = list(range(len(self.lengths)))
        rng = random.Random(self.seed + self.epoch)
        if self.weights is not None:
            # 每个原句先保留一次，再按 w-1 的概率追加一次，单轮实际重复也不超过2倍。
            order.extend(index for index, weight in enumerate(self.weights) if rng.random() < weight - 1.)
        rng.shuffle(order)
        batches, batch, largest = [], [], 0
        for index in order:
            length = self.lengths[index]
            if batch and (len(batch) >= self.max_size or max(largest, length) * (len(batch) + 1) > self.max_frames):
                batches.append(batch)
                batch, largest = [], 0
            batch.append(index)
            largest = max(largest, length)
        if batch:
            batches.append(batch)
        complete = len(batches) // self.world_size * self.world_size
        self.dropped_batches = tuple(tuple(batch) for batch in batches[complete:])
        self.dropped = len(self.dropped_batches)
        self.batches = tuple(tuple(batch) for batch in batches[self.rank:complete:self.world_size])
        if not self.batches:
            raise ValueError('完整批次不足当前分布式进程数')

    def __iter__(self):
        # 当前 iterator 的 epoch 固定，预取任务在进程间传递后仍携带明确轮次。
        epoch = self.epoch
        for batch in self.batches[self.cursor:]:
            yield tuple((epoch, index) for index in batch) if self.epoch_indices else batch

    def __len__(self):
        return len(self.batches) - self.cursor

    def commit(self):
        if self.cursor >= len(self.batches):
            raise RuntimeError('采样器提交越界')
        self.cursor += 1
        self.consumed_batches += 1

    def next_epoch(self):
        if self.cursor != len(self.batches):
            raise RuntimeError('不能跳过未消费批次')
        self.epoch += 1
        self.cursor = 0
        self.epoch_start_batches = self.consumed_batches
        self._plan()

    def state_dict(self):
        return {'schema_version': 3, 'lengths_hash': stable_hash(self.lengths), 'weights_hash': stable_hash(self.weights), 'epoch_indices': self.epoch_indices, 'epoch': self.epoch,
            'cursor': self.cursor, 'rank': self.rank, 'world_size': self.world_size,
            'max_frames': self.max_frames, 'max_size': self.max_size, 'seed': self.seed,
            'consumed_batches': self.consumed_batches, 'epoch_start_batches': self.epoch_start_batches,
            'plan_hash': stable_hash(self.batches), 'dropped_batches': [list(batch) for batch in self.dropped_batches]}

    def load_state_dict(self, state):
        """先在临时采样器校验全部字段，失败时不污染活跃游标。"""
        if not isinstance(state, dict) or set(state) != set(self.state_dict()):
            raise ValueError('采样器状态字段缺失或含旧字段')
        for key in ('schema_version', 'lengths_hash', 'weights_hash', 'epoch_indices', 'rank', 'world_size', 'max_frames', 'max_size', 'seed'):
            if type(state[key]) is not type(self.state_dict()[key]) or state[key] != self.state_dict()[key]:
                raise ValueError(f'采样器恢复 {key} 不符')
        for name in ('epoch', 'cursor', 'consumed_batches', 'epoch_start_batches'):
            if type(state[name]) is not int or state[name] < 0:
                raise ValueError(f'采样器 {name} 必须为非负整数')
        candidate = FrameBatchSampler(self.lengths, self.max_frames, self.max_size, self.seed,
                                      rank=self.rank, world_size=self.world_size, epoch_indices=self.epoch_indices, weights=self.weights)
        if state['epoch'] > state['consumed_batches']:
            raise ValueError('采样 epoch 大于全部已消费批次，不可能来自真实训练')
        expected_start = 0
        # 各 epoch 装箱数量可能不同，恢复时重建过去计划核对累计量，不能只验下界。
        for epoch in range(state['epoch']):
            candidate.epoch = epoch
            candidate._plan()
            expected_start += len(candidate.batches)
        candidate.epoch = state['epoch']
        candidate._plan()
        if (state['cursor'] > len(candidate.batches)
                or state['consumed_batches'] != state['epoch_start_batches'] + state['cursor']
                or state['epoch_start_batches'] != expected_start
                or state['plan_hash'] != stable_hash(candidate.batches)
                or state['dropped_batches'] != [list(batch) for batch in candidate.dropped_batches]):
            raise ValueError('采样器游标、累计消费量或当前批次计划损坏')
        candidate.cursor = state['cursor']
        candidate.consumed_batches = state['consumed_batches']
        candidate.epoch_start_batches = state['epoch_start_batches']
        self.__dict__.update(candidate.__dict__)
