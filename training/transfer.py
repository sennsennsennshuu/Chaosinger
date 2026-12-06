"""v2 微调初始化：按符号迁移 embedding，按 DS 风格前缀忽略/冻结。

微调不是断点恢复：只复制显式选择的 model 或 EMA 权重，不读取旧
optimizer/scheduler/RNG/采样位置。新语料的语义校准证据仍从零开始。
本模块不创建优化器；必须在建优化器及 EMA 之前调用。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import torch
from torch import nn

from basics.config import config_from_dict
from basics.controls import registry_hash
from utils.checkpoint import CheckpointError, read_checkpoint, stable_hash


_EMBEDDINGS = {'phone.weight': 'vocabulary', 'speaker.weight': 'speakers',
               'language.weight': 'languages'}


def _patterns(value: Sequence[str], field: str) -> tuple[str, ...]:
    """列表不可被字符串逐字符代替；错写一项应中止而非悄悄忽略。"""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f'{field} 必须为参数前缀/通配符字符串列表')
    result = tuple(value)
    if (any(not isinstance(item, str) or not item.strip() or item != item.strip() for item in result)
            or len(set(result)) != len(result)):
        raise ValueError(f'{field} 含空白、非字符串或重复规则')
    return result


def _matches(name: str, pattern: str) -> bool:
    # 普通规则沿用 DS startswith；含通配符时采用大小写敏感 glob。
    return fnmatchcase(name, pattern) if any(char in pattern for char in '*?[') else name.startswith(pattern)


def _freeze_plan(model: nn.Module, patterns: Sequence[str], enabled: bool) -> dict[str, Any]:
    if type(enabled) is not bool:
        raise ValueError('freezing_enabled 必须为布尔值')
    rules = _patterns(patterns, 'frozen_params')
    parameters = dict(model.named_parameters())
    available = {name for name, parameter in parameters.items() if parameter.requires_grad}
    frozen: set[str] = set()
    if enabled:
        if not rules:
            raise ValueError('freezing_enabled=true 时 frozen_params 不能为空')
        for rule in rules:
            selected = {name for name in parameters if _matches(name, rule)}
            if not selected:
                raise ValueError(f'冻结规则未命中参数：{rule}')
            frozen.update(selected)
    trainable = sorted(available - frozen)
    if not trainable:
        raise ValueError('冻结后没有可训练参数；拒绝冻结全部模型')
    return {'enabled': enabled, 'frozen_parameters': sorted(frozen),
            'intrinsically_frozen_parameters': sorted(set(parameters) - available),
            'trainable_parameters': trainable,
            'trainable_numel': sum(parameters[name].numel() for name in trainable),
            'frozen_numel': sum(parameters[name].numel() for name in frozen)}


def apply_freezing(model: nn.Module, frozen_params: Sequence[str] = (), *,
                   enabled: bool = True, dry_run: bool = False) -> dict[str, Any]:
    """独立冻结 API，供真实模型和恢复预检 probe 在造优化器前同样调用。

    不解冻模型本来被冻结的教师，不重新载入微调父权重。规则未命中或
    将全部冻结时先失败，保证 requires_grad 不发生半次变更。
    """
    if type(dry_run) is not bool:
        raise ValueError('dry_run 必须为布尔值')
    plan = _freeze_plan(model, frozen_params, enabled)
    if not dry_run:
        parameters = dict(model.named_parameters())
        for name in plan['frozen_parameters']:
            parameters[name].requires_grad_(False)
            parameters[name].grad = None
    return {**plan, 'dry_run': dry_run}


def _tables(value: Mapping[str, Mapping[str, int]], name: str) -> dict[str, dict[str, int]]:
    """身份按完整字符串精确匹配；永不按行号或数据集名猜测别名。"""
    if not isinstance(value, Mapping) or set(value) != {'vocabulary', 'speakers', 'languages'}:
        raise ValueError(f'{name} 必须包含 vocabulary/speakers/languages 三张表')
    result = {}
    for key, table in value.items():
        if (not isinstance(table, Mapping) or len(table) < (2 if key == 'vocabulary' else 1)
                or any(not isinstance(symbol, str) or not symbol or type(index) is not int
                       for symbol, index in table.items())
                or sorted(table.values()) != list(range(len(table)))):
            raise ValueError(f'{name}.{key} 必须为非空、连续、无重号的符号→整数表')
        result[key] = dict(table)
    if result['vocabulary'].get('<pad>') != 0:
        raise ValueError(f'{name}.vocabulary 必须保留 <pad>=0')
    return result


def _check_target(model: nn.Module, tables: dict[str, dict[str, int]]) -> None:
    parameters = dict(model.named_parameters())
    for key, table in _EMBEDDINGS.items():
        parameter = parameters.get(key)
        if parameter is None or parameter.ndim != 2 or parameter.shape[0] != len(tables[table]):
            raise ValueError(f'目标模型 {key} 与当前 {table} 大小不一致')


def initialize_transfer(model: nn.Module, checkpoint: str | Path | None = None, *,
                        tables: Mapping[str, Mapping[str, int]] | None = None,
                        ignored_params: Sequence[str] = (), strict_shapes: bool = True,
                        frozen_params: Sequence[str] = (), freezing_enabled: bool = False,
                        use_ema: bool = False, dry_run: bool = False) -> dict[str, Any]:
    """从项目内 v2 .pt/latest.json 迁移权重，预检完整成功之后才修改目标。

    tables 是本次 prepared 的真实三张表；仅 checkpoint 非空时必需。
    strict_shapes=false 与 DS 一样跳过尺寸不符的层，但 embedding 在
    特征维度相同的前提下始终按符号迁移，新增行保留新模型初始化。
    checkpoint=None 时只应用冻结，可直接用于关闭微调的首次训练。
    返回普通 JSON 可序列化审计字典；dry_run 不改权重/梯度/RNG/文件。
    """
    if any(type(value) is not bool for value in (strict_shapes, use_ema, dry_run)):
        raise ValueError('strict_shapes/use_ema/dry_run 必须为布尔值')
    rules = _patterns(ignored_params, 'finetune_ignored_params')
    freeze = _freeze_plan(model, frozen_params, freezing_enabled)
    if checkpoint is None:
        if rules or use_ema:
            raise ValueError('忽略参数或选择 EMA 需要提供微调 checkpoint')
        return {'initialized': False, 'source': None, 'dry_run': dry_run,
                'freezing': apply_freezing(model, frozen_params, enabled=freezing_enabled, dry_run=dry_run)}
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError('微调必须在首个反向传播/优化器更新之前初始化')
    target_tables = _tables(tables, 'target_tables')
    _check_target(model, target_tables)
    # 复用正式安全读取器：weights_only=True、CPU 映射、SHA/registry/表摘要。
    payload = read_checkpoint(checkpoint)
    source_config = config_from_dict(payload['config'])
    target_config = getattr(model, 'config', None)
    if target_config is None or not hasattr(target_config, 'to_dict'):
        raise ValueError('微调模型必须携带当前 v2 Config')
    if (source_config.model.registration_control_revision != target_config.model.registration_control_revision
            or payload['registry_hash'] != registry_hash(target_config.model.registration_control_revision)):
        raise CheckpointError('微调源声乐控制 registry 不兼容，不能只按维度载入')
    if (source_config.audio != target_config.audio or
            source_config.model.mel_mean != target_config.model.mel_mean or
            source_config.model.mel_std != target_config.model.mel_std):
        raise CheckpointError('微调源的采样率/Mel 时基/归一化与当前模型不一致')
    source_tables = _tables({name: payload[name] for name in target_tables}, 'source_tables')
    source = payload['ema'] if use_ema else payload['model']
    if source is None:
        raise CheckpointError('微调明确请求 EMA，但 checkpoint 没有 EMA 权重')
    target = model.state_dict()
    all_names = set(source) | set(target)
    ignored: set[str] = set()
    for rule in rules:
        selected = {name for name in all_names if _matches(name, rule)}
        if not selected:
            raise ValueError(f'忽略规则未命中任何源/目标参数：{rule}')
        ignored.update(selected)
    parameters = dict(model.named_parameters())
    missing = sorted(set(target) - set(source) - ignored)
    unexpected = sorted(set(source) - set(target) - ignored)
    if missing or unexpected:
        raise CheckpointError(f'微调权重键不匹配；缺少={missing}，多余={unexpected}；请显式 ignored_params')
    prepared: dict[str, torch.Tensor] = {}
    skipped: dict[str, dict[str, list[int]]] = {}
    mappings: dict[str, Any] = {}
    for name, current in target.items():
        if name in ignored:
            continue
        original = source[name]
        if original.dtype != current.dtype or original.layout != current.layout or original.layout != torch.strided:
            raise CheckpointError(f'微调 {name} 的 dtype/layout 不一致，拒绝静默转换')
        if name in _EMBEDDINGS:
            key = _EMBEDDINGS[name]
            old_table, new_table = source_tables[key], target_tables[key]
            if original.ndim != 2 or original.shape[0] != len(old_table):
                raise CheckpointError(f'微调源 {name} 行数与 {key} 身份表不一致')
            shape_matches = original.shape[1:] == current.shape[1:]
        else:
            shape_matches = original.shape == current.shape
        if not shape_matches:
            if strict_shapes:
                raise CheckpointError(f'微调 {name} 尺寸不一致：{tuple(original.shape)} → {tuple(current.shape)}')
            skipped[name] = {'source': list(original.shape), 'target': list(current.shape)}
            continue
        if name in _EMBEDDINGS:
            # 即使表长完全相同，也不能直接复制整矩阵；两表可能重排了行。
            shared = sorted(set(old_table) & set(new_table), key=new_table.__getitem__)
            value = current.detach().clone()
            if shared:
                destination = torch.tensor([new_table[symbol] for symbol in shared], device=value.device)
                selection = torch.tensor([old_table[symbol] for symbol in shared], device=original.device)
                value.index_copy_(0, destination, original.index_select(0, selection).to(value.device))
            prepared[name] = value
            mappings[key] = {'copied_symbols': shared,
                             'new_symbols': sorted(set(new_table) - set(old_table)),
                             'dropped_symbols': sorted(set(old_table) - set(new_table)),
                             'rows': [[old_table[symbol], new_table[symbol]] for symbol in shared]}
        else:
            prepared[name] = original.detach().to(current.device).clone()
    if not any(name in parameters for name in prepared):
        raise ValueError('忽略/尺寸过滤后没有任何网络权重可迁移')
    report = {'initialized': not dry_run, 'source': str(checkpoint), 'source_step': payload['step'],
              'weights': 'ema' if use_ema else 'model', 'dry_run': dry_run,
              'loaded_parameters': sorted(prepared), 'ignored_parameters': sorted(ignored),
              'shape_skipped': skipped, 'identity_mapping': mappings,
              'source_table_hashes': {name: stable_hash(table) for name, table in source_tables.items()},
              'target_table_hashes': {name: stable_hash(table) for name, table in target_tables.items()},
              'restored_training_state': False, 'initial_step': 0,
              'freezing': {**freeze, 'dry_run': dry_run}}
    if dry_run:
        return report
    # 备份只包含实际改写的张量；万一设备复制/自定义加载钩子报错仍能恢复。
    backup = {name: target[name].detach().clone() for name in prepared}
    before_flags = {name: parameter.requires_grad for name, parameter in parameters.items()}
    try:
        with torch.no_grad():
            for name, value in prepared.items():
                target[name].copy_(value)
        apply_freezing(model, frozen_params, enabled=freezing_enabled)
    except BaseException:
        with torch.no_grad():
            for name, value in backup.items():
                target[name].copy_(value)
        for name, parameter in parameters.items():
            parameter.requires_grad_(before_flags[name])
        raise
    return report
