"""原生 v3 共用调度，正式训练在数据集边界交接完整状态。

正式交接要求完整表一致；单独的权重迁移工具仍支持工程夹具和扩展歌手。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
import yaml

from basics.config import (artifact_path, checkpoint_input, prepared_cache_path,
                           project_path, config_from_dict, TrainingConfig, PROJECT_ROOT)
from basics.contract import require_contract
from basics.phonemes import vocabulary_size, PHONEME_METADATA_FIELDS
from preprocessing.v3_cache import validate_tables
from utils.checkpoint import CheckpointError, read_checkpoint, resolve_checkpoint_reference, stable_hash


# 正式 VAR / ACO 共用同一累计步轴。此分界随 _training_identity 验签。
# 不扩展数据生产方使用的配置结构，保持已冻结的自动标注和二进制缓存可读。
PRETRAIN_END_STEP = 50_000


@dataclass(frozen=True)
class StageWindow:
    stage_start: int
    stage_end: int

    @property
    def stage_updates(self):
        return self.stage_end - self.stage_start


def stage_window(training, *, engineering=False):
    """以成功更新计数，左开右闭。旧的短单阶段工程夹具保留独立时钟。"""
    end = training.max_steps
    if type(end) is not int or end <= 0:
        raise ValueError('训练累计终点必须为正整数')
    if engineering and end < PRETRAIN_END_STEP:
        return StageWindow(0, end)
    if training.dataset_stage == 'pretrain':
        return StageWindow(0, min(end, PRETRAIN_END_STEP))
    if training.dataset_stage != 'finetune' or end <= PRETRAIN_END_STEP:
        raise ValueError('精调累计终点必须大于预训练分界')
    return StageWindow(PRETRAIN_END_STEP, end)


def final_stage(training):
    """跨模型的教师与联动验证固定看同一终点，不能随当前数据索引切换。"""
    return 'finetune' if training.max_steps > PRETRAIN_END_STEP else 'pretrain'


def prepared_dir_for_stage(config, stage):
    """选择缓存目录，正式目录只切换索引，旧目录仍可显式读取。

    在修改配置前校验路径。只有历史默认值需要重定位，用户经 prepared_dir
    或顶层 binary_data_dir 指定的独立目录始终优先于 dataset.yaml。
    """
    prepared = config.training.prepared_dir
    root = prepared_cache_path(prepared, allow_base=True)
    relative = root.relative_to(PROJECT_ROOT)
    # 默认路径不能依赖旧目录是否还在磁盘上。显式旧清单通过 --manifest 选择。
    official = {Path(base) / suffix for base in ('data/binary', 'work/data')
                for suffix in ('', 'pretrain', 'finetune')}
    # 工作区指向实际存在的清单时允许显式选择。若只存在一个阶段索引，
    # 缺少另一阶段应由读取器报错，不能回退到另一个数据集。
    if relative.is_relative_to('work') and any(
            (root / name).is_file() for name in ('manifest.json', 'index_pretrain.json', 'index_finetune.json')):
        return prepared
    if relative not in official:
        return prepared

    document = yaml.safe_load(project_path(config.dataset_config, output=True).read_text(
        encoding='utf-8-sig'))
    if not isinstance(document, dict):
        raise ValueError('dataset.yaml 必须是配置映射')
    base = document.get('binary_data_dir', 'data/binary')
    if not isinstance(base, str) or not base.strip():
        raise ValueError('binary_data_dir 必须为非空项目相对缓存路径')
    # binary_data_dir 就是索引和两份 data 所在的目录，不再拼接阶段子目录。
    return prepared_cache_path(base, allow_base=True).relative_to(PROJECT_ROOT).as_posix()


def configure_stage(config, stage, *, init_checkpoint=None, use_ema=None, target_speakers=None):
    """就地设置阶段并返回同一 Config；CLI 在 run_training 前调用此明确入口。

    默认检查点按阶段分开，特征目录由两个阶段共享。显式自定义目录保留。
    此函数不加载模型、不写文件，是否首次初始化由 runner 根据 latest.json 决定。
    """
    if use_ema is None:
        use_ema = config.training.init_use_ema if config.training.max_steps <= PRETRAIN_END_STEP else False
    if stage not in ('pretrain', 'finetune') or type(use_ema) is not bool:
        raise ValueError('阶段仅允许 pretrain/finetune，use_ema 必须为 bool')
    t = config.training
    old_stage = t.dataset_stage
    if init_checkpoint is not None:
        checkpoint_input(init_checkpoint)
    if isinstance(target_speakers, (str, bytes)):
        raise ValueError('target_speakers 必须为歌手列表，不能传单个字符串')
    speakers = list(t.target_speakers if target_speakers is None else target_speakers)
    if (any(not isinstance(name, str) or not name.strip() or name != name.strip() for name in speakers)
            or len(set(speakers)) != len(speakers)):
        raise ValueError('target_speakers 必须为无重复的完整歌手名列表')
    if stage == 'pretrain' and (init_checkpoint is not None or speakers):
        raise ValueError('预训练不接受跨阶段初始化或精调歌手筛选')
    prepared_dir = prepared_dir_for_stage(config, stage)
    t.dataset_stage = stage
    t.prepared_dir = prepared_dir
    # learning_rate、warmup_steps 由同一份配置或 overlay 决定，换数据不覆盖它们。
    t.init_checkpoint = init_checkpoint if init_checkpoint is not None else (t.init_checkpoint if stage == old_stage else None)
    t.init_use_ema = use_ema
    t.target_speakers = sorted(speakers)
    official = f'work/checkpoints/{config.task}'
    if t.output_dir in (official, official + '/pretrain', official + '/finetune'):
        t.output_dir = official + '/' + stage
    return config


def _config_hash(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode('utf-8')).hexdigest()


def resolve_resume_provenance(config, resume=None, *, explicit_fields=()):
    """Dataset 构造前补齐省略的恢复来源，返回 (resume路径, 已验签payload)。

    只有四个来源字段允许从 checkpoint 补默认。用户显式指定的字段、非默认
    配置值及其它任何配置均不能被覆盖；最后 runner 仍比对完整 to_dict/hash。
    payload 直接交给 runner.restore，避免大模型重复反序列化。
    """
    allowed = {'dataset_stage', 'init_checkpoint', 'init_use_ema', 'target_speakers'}
    if isinstance(explicit_fields, (str, bytes)):
        raise ValueError('resume_explicit_fields 必须为字段名集合')
    explicit = set(explicit_fields)
    if not explicit <= allowed:
        raise ValueError('未知恢复显式字段：' + ','.join(sorted(explicit - allowed)))
    if resume is None:
        latest = artifact_path(config.training.output_dir) / 'latest.json'
        if not latest.is_file():
            return None, None
        resume = latest.relative_to(PROJECT_ROOT).as_posix()
    payload = read_checkpoint(resume)
    values = payload.get('config')
    if (payload.get('training_state_version') != 3 or not isinstance(values, dict)
            or values.get('schema_version') != 3 or payload.get('config_hash') != _config_hash(values)):
        raise CheckpointError('恢复来源缺少完整 schema3 config/hash/训练状态')
    require_contract(payload.get('state_contract'))
    if payload.get('task') != config.task or values.get('task') != config.task:
        raise CheckpointError('恢复来源的 VAR/ACO 任务不符')
    saved = values.get('training')
    if not isinstance(saved, dict) or not allowed <= saved.keys():
        raise CheckpointError('恢复来源缺少阶段/初始化/曝光信息')
    if (saved['dataset_stage'] not in ('pretrain', 'finetune') or type(saved['init_use_ema']) is not bool
            or not isinstance(saved['target_speakers'], list)
            or any(not isinstance(name, str) or not name.strip() for name in saved['target_speakers'])
            or len(set(saved['target_speakers'])) != len(saved['target_speakers'])):
        raise CheckpointError('恢复来源的阶段/EMA/歌手字段类型非法')
    if saved['init_checkpoint'] is not None:
        checkpoint_input(saved['init_checkpoint'])
    defaults, current = TrainingConfig(), config.training
    decisions = {}
    for name in sorted(allowed):
        value, wanted = getattr(current, name), saved[name]
        if value != wanted:
            if name in explicit or value != getattr(defaults, name):
                raise CheckpointError('用户显式或非默认恢复参数不同：' + name)
        decisions[name] = deepcopy(wanted if name not in explicit else value)
    if decisions['dataset_stage'] not in ('pretrain', 'finetune'):
        raise CheckpointError('恢复阶段非法')
    if current.dataset_stage != decisions['dataset_stage']:
        configure_stage(config, decisions['dataset_stage'], init_checkpoint=decisions['init_checkpoint'],
            use_ema=decisions['init_use_ema'], target_speakers=decisions['target_speakers'])
    for name, value in decisions.items():
        setattr(current, name, value)
    return str(resume), payload


def dataset_switch(config, payload, path, digest, start):
    """校验正式 50k 交接。仅数据选择和文件位置可变；不改写父断点或它的来源身份。

    调用方还会按同阶段恢复的标准检查源码、表、冻结教师、优化器槽、EMA 和 RNG。
    旧采样器属于另一份索引，不能用它的游标去跳过新数据中的句子。
    """
    t = config.training
    parent = payload['config']
    if (not start or t.dataset_stage != 'finetune' or t.init_use_ema
            or payload['step'] != start or payload['initialization'] is not None
            or not isinstance(parent, dict) or payload['config_hash'] != _config_hash(parent)):
        raise CheckpointError('仅可从预训练分界的完整原始状态继续，不能用 EMA 覆盖训练参数')
    prior = parent.get('training')
    if (not isinstance(prior, dict) or prior.get('dataset_stage') != 'pretrain'
            or prior.get('init_checkpoint') is not None or prior.get('target_speakers') != []):
        raise CheckpointError('切换数据集的父断点必须是同任务预训练终点')
    expected = config.to_dict()
    # 保留完整的网络、优化器、损失、教师、批次及学习率配置比对。
    for key in ('dataset_stage', 'prepared_dir', 'output_dir', 'init_checkpoint', 'init_use_ema', 'target_speakers'):
        expected['training'][key] = prior.get(key)
    if expected != parent or expected['task'] != payload['task']:
        raise CheckpointError('切换数据集时训练配置不同')
    return {'schema_version': 3, 'kind': 'dataset_switch', 'source': t.init_checkpoint,
            'resolved_source': path.relative_to(PROJECT_ROOT).as_posix(), 'source_sha256': digest,
            'source_config_hash': payload['config_hash'], 'source_identity': payload['source_identity'],
            'source_data_identity': payload['data_identity'], 'source_step': start,
            'target_tables_hash': stable_hash(payload['tables']), 'initial_global_step': start,
            'weights': 'model', 'reset': ['sampler']}


def initialize_transfer(model, checkpoint, *, tables, use_ema=True, dry_run=False, engineering=False):
    """严格 pretrain→finetune；先完整预检再写入，不支持旧忽略规则或尺寸跳过。"""
    if type(use_ema) is not bool or type(dry_run) is not bool:
        raise ValueError('use_ema/dry_run 必须为 bool')
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError('跨阶段初始化必须发生在任何反向之前')
    target_config = model.config
    if target_config.training.dataset_stage != 'finetune':
        raise CheckpointError('权重热启动只用于 finetune 阶段')
    checkpoint_input(checkpoint)
    source_path, source_sha = resolve_checkpoint_reference(checkpoint)
    payload = read_checkpoint(source_path.relative_to(PROJECT_ROOT))
    require_contract(payload.get('state_contract'))
    values = payload.get('config')
    if (not isinstance(values, dict) or values.get('schema_version') != 3
            or payload.get('config_hash') != _config_hash(values)):
        raise CheckpointError('预训练根配置/hash 缺失或被修改')
    if not engineering:
        config_from_dict(values)
    if (values.get('task') != target_config.task or payload.get('task') != target_config.task
            or values.get('training', {}).get('dataset_stage') != 'pretrain'):
        raise CheckpointError('必须从同任务的 pretrain 初始化 finetune，阶段不能混用 VAR/ACO')
    # 累计进度必须来自真正的同任务分界断点，不能给任意早期权重平添更新数。
    start = stage_window(target_config.training, engineering=engineering).stage_start
    if start and payload['step'] != start:
        raise CheckpointError('精调父权重步数必须等于预训练分界')
    if values.get('model') != target_config.to_dict()['model'] or values.get('audio') != target_config.audio:
        raise CheckpointError('跨阶段必须保持相同完整模型结构及音频归一化合同')
    # 磁盘检查点和调用方完整表都必须显式保存策略元数据，不能让校验器的默认值
    # 替代丢失的训练来源声明，否则旧表会被无声解释成另一套全局/合并策略。
    for description, raw_tables in (('源检查点', payload.get('tables')), ('目标', tables)):
        if not isinstance(raw_tables, dict) or not set(PHONEME_METADATA_FIELDS) <= raw_tables.keys():
            raise CheckpointError(description + '缺少完整词表元数据')
    source_tables = validate_tables(payload.get('tables'))
    target_tables = validate_tables(tables)
    # SPEC C 冻结合同：合并词表允许多键共享ID，但跨阶段不得改键、扩词、
    # 重排行号或重解释共享策略。只有歌手表可按名字扩展；OOV必须先明确拒绝。
    for name in ('vocabulary', 'languages', 'global_phonemes', 'merged_phoneme_groups', 'dictionary_sha256'):
        if source_tables[name] != target_tables[name]:
            raise CheckpointError('跨阶段不允许更换/扩展/重排 ' + name)
    old_speakers, new_speakers = source_tables['speakers'], target_tables['speakers']
    if not set(old_speakers).issubset(new_speakers):
        raise CheckpointError('目标歌手表必须保留全部预训练歌手，只允许扩展/按名字重排')
    source = payload.get('ema') if use_ema else payload['model']
    target = model.state_dict()
    if not isinstance(source, dict) or set(source) != set(target):
        raise CheckpointError('选择的预训练 model/EMA 参数键不完整')
    copied = sorted(old_speakers, key=new_speakers.__getitem__)
    added = sorted(set(new_speakers) - set(old_speakers), key=new_speakers.__getitem__)
    prepared = {}
    seed = target_config.training.seed + 131071
    for name, current in target.items():
        original = source[name]
        if (not isinstance(original, torch.Tensor) or original.dtype != current.dtype
                or original.layout != torch.strided or not torch.isfinite(original).all()):
            raise CheckpointError('初始化张量类型/数值非法：' + name)
        if name.endswith('_chaosinger_contract_revision') and original.item() != 3:
            raise CheckpointError('初始化权重不是 revision3')
        if name == 'phone.weight':
            # 唯一ID数量才是embedding行数；完整映射已逐项比对，不做任何音素迁移。
            if (original.ndim != 2 or current.ndim != 2
                    or original.shape[0] != vocabulary_size(source_tables['vocabulary'])
                    or current.shape[0] != vocabulary_size(target_tables['vocabulary'])
                    or original.shape != current.shape):
                raise CheckpointError('音素 embedding 行数与冻结共享 vocabulary 不一致')
            prepared[name] = original
        elif name == 'speaker.weight':
            if (original.ndim != 2 or current.ndim != 2 or original.shape[0] != len(old_speakers)
                    or current.shape[0] != len(new_speakers) or original.shape[1:] != current.shape[1:]):
                raise CheckpointError('歌手 embedding 大小与完整身份表不一致')
            value = current.detach().cpu().clone()
            for symbol in copied:
                value[new_speakers[symbol]].copy_(original[old_speakers[symbol]])
            # 新歌手以已学歌手均值加小扰动初始化；局部固定 RNG 不污染训练随机流。
            generator = torch.Generator().manual_seed(seed)
            center = original.float().mean(0)
            scale = original.float().square().mean().sqrt().clamp_min(1e-3) * .01
            for symbol in added:
                noise = torch.randn(center.shape, generator=generator)
                value[new_speakers[symbol]].copy_((center + scale * noise).to(value.dtype))
            prepared[name] = value
        else:
            if original.shape != current.shape:
                raise CheckpointError('跨阶段参数尺寸不同，禁止缩小/低秩/跳过：' + name)
            prepared[name] = original
    if not {'speaker.weight', 'phone.weight'} <= prepared.keys():
        raise CheckpointError('目标模型缺少明确的 speaker.weight/phone.weight')
    report = {'schema_version': 3, 'kind': 'pretrain_to_finetune', 'source': str(checkpoint),
        'source_sha256': source_sha, 'resolved_source': source_path.relative_to(PROJECT_ROOT).as_posix(), 'source_step': payload['step'], 'weights': 'ema' if use_ema else 'model',
        'source_config_hash': payload['config_hash'], 'target_stage': 'finetune',
        'copied_speakers': copied, 'added_speakers': added,
        'vocabulary_unchanged': True, 'phoneme_metadata_unchanged': True,
        'source_vocab_size': vocabulary_size(source_tables['vocabulary']),
        'target_vocab_size': vocabulary_size(target_tables['vocabulary']),
        'speaker_rows': {name: {'source': old_speakers[name], 'target': new_speakers[name]} for name in copied},
        'new_speaker_initializer': {'kind': 'pretrained_mean_plus_small_noise', 'seed': seed, 'relative_rms': .01},
        'source_tables_hash': stable_hash(source_tables), 'target_tables_hash': stable_hash(target_tables),
        'reset': ['optimizer', 'learning_rate', 'step', 'rng', 'sampler', 'ema_updates'],
        'initial_step': 0, 'initial_global_step': start, 'dry_run': dry_run}
    if not dry_run:
        # 全部字段已预检，使用模型自己的严格 revision3 加载钩子。
        model.load_state_dict(prepared, strict=True)
    return report


__all__ = ['stage_window', 'final_stage', 'configure_stage', 'prepared_dir_for_stage',
           'resolve_resume_provenance', 'dataset_switch', 'initialize_transfer']
