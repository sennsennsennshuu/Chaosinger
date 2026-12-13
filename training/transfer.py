"""原生 v3 两阶段初始化；与完整同阶段断点恢复严格分离。

预训练到精调仅复制选定 raw/EMA 网络张量。完整词表、共享策略、词典内容身份
和语言表严格一致；仅歌手可按名称扩展。优化器、调度、RNG、采样器不继承。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch
import yaml

from basics.config import (artifact_path, prepared_cache_path, project_path,
                           config_from_dict, TrainingConfig, PROJECT_ROOT)
from basics.contract import require_contract
from basics.phonemes import vocabulary_size, PHONEME_METADATA_FIELDS
from preprocessing.v3_cache import validate_tables
from utils.checkpoint import CheckpointError, read_checkpoint, resolve_checkpoint_reference, stable_hash


def _prepared_dir_for_stage(config, stage):
    """仅为官方默认缓存接入 dataset.yaml；显式自定义 prepared_dir 原样优先。

    校验发生在修改训练配置之前。这里只读配置，不扫描原始数据、不建目录；
    --manifest 的更高优先级仍由现有 CLI/runner 处理。
    """
    prepared = config.training.prepared_dir
    prepared_cache_path(prepared, allow_base=True)
    normalized = Path(prepared.replace('\\', '/')).as_posix()
    official = {base + suffix for base in ('artifacts/data', 'data/binary')
                for suffix in ('', '/pretrain', '/finetune')}
    if normalized not in official:
        return prepared
    document = yaml.safe_load(project_path(config.dataset_config, output=True).read_text(
        encoding='utf-8-sig')) or {}
    if not isinstance(document, dict):
        raise ValueError('dataset.yaml 必须是配置映射')
    base = document.get('binary_data_dir', 'artifacts/data')
    if not isinstance(base, str) or not base.strip():
        raise ValueError('binary_data_dir 必须为非空项目相对缓存路径')
    prepared_cache_path(base, allow_base=True)
    selected = (Path(base.replace('\\', '/')) / stage).as_posix()
    prepared_cache_path(selected)
    return selected


def configure_stage(config, stage, *, init_checkpoint=None, use_ema=True, target_speakers=None):
    """就地设置阶段并返回同一 Config；CLI 在 run_training 前调用此明确入口。

    output_dir 与 prepared_dir 的正式默认目录同时按阶段切换；显式自定义目录保留。此函数不加载
    模型、不写文件；是否首次初始化由 runner 根据 latest.json 严格决定。
    """
    if stage not in ('pretrain', 'finetune') or type(use_ema) is not bool:
        raise ValueError('阶段仅允许 pretrain/finetune，use_ema 必须为 bool')
    t = config.training
    old_stage = t.dataset_stage
    if init_checkpoint is not None:
        artifact_path(init_checkpoint)
    if isinstance(target_speakers, (str, bytes)):
        raise ValueError('target_speakers 必须为歌手列表，不能传单个字符串')
    speakers = list(t.target_speakers if target_speakers is None else target_speakers)
    if (any(not isinstance(name, str) or not name.strip() or name != name.strip() for name in speakers)
            or len(set(speakers)) != len(speakers)):
        raise ValueError('target_speakers 必须为无重复的完整歌手名列表')
    if stage == 'pretrain' and (init_checkpoint is not None or speakers):
        raise ValueError('预训练不接受跨阶段初始化或精调歌手筛选')
    prepared_dir = _prepared_dir_for_stage(config, stage)
    t.dataset_stage = stage
    t.prepared_dir = prepared_dir
    t.learning_rate = t.pretrain_learning_rate if stage == 'pretrain' else t.finetune_learning_rate
    t.warmup_steps = t.pretrain_warmup_steps if stage == 'pretrain' else t.finetune_warmup_steps
    t.init_checkpoint = init_checkpoint if init_checkpoint is not None else (t.init_checkpoint if stage == old_stage else None)
    t.init_use_ema = use_ema
    t.target_speakers = sorted(speakers)
    official = f'artifacts/checkpoints/{config.task}'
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
        artifact_path(saved['init_checkpoint'])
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
        previous_lr, previous_warmup = current.learning_rate, current.warmup_steps
        stage_lr = current.pretrain_learning_rate if current.dataset_stage == 'pretrain' else current.finetune_learning_rate
        stage_warmup = current.pretrain_warmup_steps if current.dataset_stage == 'pretrain' else current.finetune_warmup_steps
        configure_stage(config, decisions['dataset_stage'], init_checkpoint=decisions['init_checkpoint'],
            use_ema=decisions['init_use_ema'], target_speakers=decisions['target_speakers'])
        # 用户自定义的有效 LR/warmup 不因自动推断阶段而被悄悄改回默认。
        if previous_lr != stage_lr:current.learning_rate = previous_lr
        if previous_warmup != stage_warmup:current.warmup_steps = previous_warmup
    for name, value in decisions.items():
        setattr(current, name, value)
    return str(resume), payload


def initialize_transfer(model, checkpoint, *, tables, use_ema=True, dry_run=False, engineering=False):
    """严格 pretrain→finetune；先完整预检再写入，不支持旧忽略规则或尺寸跳过。"""
    if type(use_ema) is not bool or type(dry_run) is not bool:
        raise ValueError('use_ema/dry_run 必须为 bool')
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError('跨阶段初始化必须发生在任何反向之前')
    target_config = model.config
    if target_config.training.dataset_stage != 'finetune':
        raise CheckpointError('权重热启动只用于 finetune 阶段')
    artifact_path(checkpoint)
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
        'initial_step': 0, 'dry_run': dry_run}
    if not dry_run:
        # 全部字段已预检，使用模型自己的严格 revision3 加载钩子。
        model.load_state_dict(prepared, strict=True)
    return report


__all__ = ['configure_stage', 'resolve_resume_provenance', 'initialize_transfer']
