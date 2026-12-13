"""统一构建 Muon/AdamW 并在恢复前检查完整分流、超参数和状态槽。

runner 只需调用本模块两个公开入口；本模块不创建模型、不读取数据、不启动训练。
校验基于实际 Parameter 对象映射到 runner 提供的全局名称，不依赖子分组重排。
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
from typing import Any

import torch
from torch import nn

from modules.optimizer.chained_optimizer import ChainedOptimizer
from modules.optimizer.adamw import DeviceAwareAdamW
from modules.optimizer.muon import Muon, Muon_AdamW, get_params_for_muon, adamw_args_for_device
from utils.checkpoint import CheckpointError


MUON_CLASS = 'modules.optimizer.muon.Muon_AdamW'
_ADAM_CLASSES = {'AdamW', 'torch.optim.AdamW', 'torch.optim.adamw.AdamW'}
_MUON_CLASSES = {'Muon_AdamW', MUON_CLASS}
_MUON_KEYS = {'weight_decay', 'momentum', 'nesterov', 'ns_steps'}
_ADAM_KEYS = {'weight_decay', 'betas', 'eps', 'amsgrad', 'maximize', 'foreach', 'fused',
              'capturable', 'differentiable'}


def _value(config: Any, name: str, default: Any) -> Any:
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def _number(name: str, value: Any, *, positive: bool = False) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (value <= 0 if positive else value < 0)):
        raise ValueError(f'{name} 必须是有限{"正" if positive else "非负"}数')
    return value


def _arguments(value: Any, allowed: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) - allowed:
        raise ValueError(f'{label} 必须是参数映射且仅允许 {sorted(allowed)}；学习率由外层统一调度')
    result = dict(value)
    for name in ('weight_decay', 'momentum', 'eps'):
        if name in result:
            _number(f'{label}.{name}', result[name], positive=name == 'eps')
    for name in ('nesterov', 'amsgrad', 'maximize', 'capturable', 'differentiable'):
        if name in result and type(result[name]) is not bool:
            raise ValueError(f'{label}.{name} 必须是布尔值')
    for name in ('foreach', 'fused'):
        if name in result and result[name] is not None and type(result[name]) is not bool:
            raise ValueError(f'{label}.{name} 必须是布尔值或 null')
    if result.get('capturable') or result.get('differentiable'):
        raise ValueError('当前可恢复训练不支持 capturable/differentiable AdamW')
    if result.get('foreach') and result.get('fused'):
        raise ValueError('AdamW foreach 与 fused 不能同时启用')
    if 'momentum' in result and result['momentum'] >= 1:
        raise ValueError('Muon momentum 必须小于 1')
    if 'ns_steps' in result and (type(result['ns_steps']) is not int or result['ns_steps'] < 1):
        raise ValueError('Muon ns_steps 必须是正整数')
    if 'betas' in result:
        betas = result['betas']
        if not isinstance(betas, (list, tuple)) or len(betas) != 2:
            raise ValueError('AdamW betas 必须包含两个有限的 [0,1) 数')
        for beta in betas:
            _number('AdamW.beta', beta)
            if beta >= 1:
                raise ValueError('AdamW beta 必须小于 1')
        result['betas'] = tuple(betas)
    return result


def build_optimizer(model: nn.Module, config: Any) -> torch.optim.Optimizer:
    """接受 Config、TrainingConfig 或等价映射，返回单个可被 AMP/调度器管理的优化器。"""
    training = _value(config, 'training', config)
    class_name = _value(training, 'optimizer_cls', MUON_CLASS)
    lr = _number('training.learning_rate', _value(training, 'learning_rate', 1.5e-4), positive=True)
    decay = _number('training.weight_decay', _value(training, 'weight_decay', .01))
    muon_args = _arguments(_value(training, 'muon_args', {}), _MUON_KEYS, 'training.muon_args')
    adam_args = _arguments(_value(training, 'adamw_args', {}), _ADAM_KEYS, 'training.adamw_args')
    # 保留旧 AdamW 的确定性默认值；可显式配置 foreach/fused，但不偷偷切换实现。
    adam_args = {'betas': (.9, .999), 'eps': 1e-8, 'foreach': False, 'fused': False, **adam_args}
    if class_name in _MUON_CLASSES:
        optimizer = Muon_AdamW(model, lr=lr, weight_decay=decay, muon_args=muon_args, adamw_args=adam_args)
        optimizer_routing_report(model, optimizer)
        return optimizer
    if class_name in _ADAM_CLASSES:
        parameters = [p for p in model.parameters() if p.requires_grad]
        if not parameters:
            raise ValueError('没有可训练参数')
        # 构建前按实际设备解析 fused；配置校验与严格断点 validator 保持原样。
        adam_args = adamw_args_for_device(parameters, adam_args)
        optimizer = DeviceAwareAdamW(parameters, lr=lr, **{'weight_decay': decay, **adam_args})
        optimizer_routing_report(model, optimizer)
        return optimizer
    raise ValueError(f'不支持的 optimizer_cls: {class_name!r}；只接受自定义 Muon_AdamW 或 AdamW')


def learning_rate_for_update(config: Any, update: int) -> float:
    """计算第 update 次实际优化器更新的 LR，完全不读取最终 max_steps。

    固定参考余弦只取缓降前段，之后每完整 decay_steps 次更新衰减；边界后的
    第一次更新使用衰减值，与 optimizer.step() 之后调用 StepLR 的时钟一致。
    公开纯函数供训练器与配置专项测试共用，避免延长训练时曲线被重新拉伸。
    """
    if type(update) is not int or update < 1:
        raise ValueError('update 必须为从 1 开始的实际优化器更新编号')
    training = _value(config, 'training', config)
    if _value(training, 'lr_scheduler', 'warmup_step') != 'warmup_step':
        raise ValueError('v3 学习率只支持固定时钟 warmup_step')
    base = _number('learning_rate', _value(training, 'learning_rate', 1.5e-4), positive=True)
    # 接受省略字段的映射/对象时，也必须与 384d 正式配置的默认预热一致。
    warmup = _value(training, 'warmup_steps', 2500)
    slow = _value(training, 'lr_slow_start_steps', 20000)
    reference = _value(training, 'lr_slow_start_reference_steps', 100000)
    interval = _value(training, 'lr_decay_steps', 5000)
    gamma = _number('lr_decay_gamma', _value(training, 'lr_decay_gamma', .8), positive=True)
    if (any(type(item) is not int for item in (warmup, slow, reference, interval))
            or warmup < 0 or slow < 0 or reference < 1 or interval < 1 or gamma >= 1
            or (slow and not warmup < slow < reference)):
        raise ValueError('固定 LR 预热、缓降参考周期或衰减间隔越界')
    if warmup and update <= warmup:
        return base * update / warmup
    boundary = warmup
    if slow:
        position = (min(update, slow) - warmup) / (reference - warmup)
        base *= .5 * (1. + math.cos(math.pi * position))
        if update <= slow:
            return base
        boundary = slow
    periods = max(0, update - boundary - 1) // interval
    return base * gamma ** periods


def optimizer_routing_report(model: nn.Module, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """按实际参数对象审计完整覆盖和唯一所有权；meta 大模型也无需分配权重。

    此检查在 build_optimizer 返回前执行，不依赖训练时才出现的梯度。冻结参数
    永不进入任一分支；Muon_AdamW 必须严格匹配模块显式标记与二维矩阵规则。
    """
    named = {id(parameter): (name, parameter) for name, parameter in model.named_parameters()
             if parameter.requires_grad}
    children = optimizer.optimizers if isinstance(optimizer, ChainedOptimizer) else [optimizer]
    expected_muon = ({id(parameter) for parameter in get_params_for_muon(model)}
                     if isinstance(optimizer, Muon_AdamW) else None)
    seen = set()
    report: dict[str, Any] = {
        'trainable_tensors': len(named),
        'trainable_parameters': sum(parameter.numel() for _, parameter in named.values()),
        'frozen_tensors': sum(not parameter.requires_grad for parameter in model.parameters()),
        'muon': {'tensor_count': 0, 'parameter_count': 0, 'names': []},
        'adamw': {'tensor_count': 0, 'parameter_count': 0, 'names': []},
    }
    for child in children:
        if not isinstance(child, (Muon, torch.optim.AdamW)):
            raise ValueError('参数分组审计只支持 Muon/AdamW')
        branch = 'muon' if isinstance(child, Muon) else 'adamw'
        for group in child.param_groups:
            for parameter in group['params']:
                identity = id(parameter)
                if identity not in named or identity in seen:
                    raise ValueError('优化器包含冻结/未知参数，或同一参数被重复分配')
                if expected_muon is not None and (identity in expected_muon) != (branch == 'muon'):
                    raise ValueError(f'参数 {named[identity][0]} 未按显式模块角色分流')
                seen.add(identity)
                report[branch]['tensor_count'] += 1
                report[branch]['parameter_count'] += parameter.numel()
                report[branch]['names'].append(named[identity][0])
    if seen != set(named):
        raise ValueError('优化器遗漏可训练参数')
    outer = [id(parameter) for group in optimizer.param_groups for parameter in group['params']]
    if len(outer) != len(set(outer)) or set(outer) != seen:
        raise ValueError('优化器外层参数集合存在遗漏或重复')
    return report


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckpointError(f'优化器恢复拒绝：{message}')


def _finite_lr(value: Any) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value >= 0)


def _groups(saved: dict, optimizer: torch.optim.Optimizer,
            names: dict[int, str], label: str) -> dict[int, tuple[str, nn.Parameter]]:
    """保存 ID 对应子组中的实际 Parameter，再按对象找到全局名称。"""
    reference = optimizer.state_dict()
    _require(isinstance(saved, dict) and set(saved) == {'state', 'param_groups'}, f'{label} 状态结构无效')
    groups = saved['param_groups']
    _require(isinstance(groups, list) and len(groups) == len(optimizer.param_groups), f'{label} 参数组数量不符')
    result: dict[int, tuple[str, nn.Parameter]] = {}
    seen_objects = set()
    for actual, expected, live in zip(groups, reference['param_groups'], optimizer.param_groups):
        _require(isinstance(actual, dict) and set(actual) == set(expected), f'{label} 参数组字段不符')
        identifiers = actual['params']
        _require(isinstance(identifiers, list) and all(type(i) is int for i in identifiers)
                 and identifiers == expected['params'], f'{label} 参数 ID/顺序不符')
        for key in set(expected) - {'params', 'lr'}:
            _require(actual[key] == expected[key], f'{label}.{key} 配置或路由不符')
        _require(_finite_lr(actual['lr']), f'{label} 学习率非有限或为负')
        if 'param_names' in actual:
            _require(actual['param_names'] == [names.get(id(p)) for p in live['params']],
                     f'{label} 具名参数与实际对象不符')
        for identifier, parameter in zip(identifiers, live['params']):
            _require(id(parameter) in names and parameter.requires_grad,
                     f'{label} 包含非训练参数或未知对象')
            _require(identifier not in result and id(parameter) not in seen_objects,
                     f'{label} 参数重复')
            result[identifier] = names[id(parameter)], parameter
            seen_objects.add(id(parameter))
    _require(isinstance(saved['state'], dict)
             and all(type(identifier) is int for identifier in saved['state'])
             and not (set(saved['state']) - set(result)), f'{label} 槽引用未知参数')
    return result


def _tensor(value: Any, parameter: nn.Parameter, label: str) -> None:
    _require(isinstance(value, torch.Tensor) and value.layout == torch.strided
             and value.shape == parameter.shape and value.dtype == parameter.dtype
             and not value.requires_grad and bool(torch.isfinite(value).all()),
             f'{label} 形状/精度/有限性无效')


def _counter(value: Any, step: int, label: str) -> None:
    _require(isinstance(value, torch.Tensor) and value.layout == torch.strided
             and value.ndim == 0 and not value.requires_grad and not value.is_complex()
             and value.dtype != torch.bool and bool(torch.isfinite(value)), f'{label} 不是有效标量计数')
    number = value.item()
    _require(number == int(number) and 1 <= number <= step, f'{label} 超出已完成更新范围')


def _slots(saved: dict, optimizer: torch.optim.Optimizer,
           mapping: dict[int, tuple[str, nn.Parameter]], step: int, label: str) -> None:
    amsgrad_ids = {identifier for group in saved['param_groups'] if group.get('amsgrad')
                   for identifier in group['params']}
    for identifier, slot in saved['state'].items():
        name, parameter = mapping[identifier]
        prefix = f'{label}.{name}'
        fields = ({'step', 'momentum_buffer'} if isinstance(optimizer, Muon)
                  else {'step', 'exp_avg', 'exp_avg_sq'} | ({'max_exp_avg_sq'} if identifier in amsgrad_ids else set()))
        _require(isinstance(slot, dict) and set(slot) == fields, f'{prefix} 槽字段缺失或多余')
        _counter(slot['step'], step, f'{prefix}.step')
        for key in fields - {'step'}:
            _tensor(slot[key], parameter, f'{prefix}.{key}')
        if not isinstance(optimizer, Muon):
            _require(bool((slot['exp_avg_sq'] >= 0).all()), f'{prefix} 二阶矩为负')
            if identifier in amsgrad_ids:
                _require(bool((slot['max_exp_avg_sq'] >= slot['exp_avg_sq']).all()),
                         f'{prefix} AMSGrad 最大二阶矩无效')


def validate_optimizer_state(saved: dict[str, Any], optimizer: torch.optim.Optimizer,
                             parameters: list[tuple[str, nn.Parameter]], step: int) -> None:
    """预检通过后才加载；失败保持原状态，抛出 runner 已有的 CheckpointError。

    缺少梯度的冻结/条件分支不要求凭空存在动量，但存在的槽必须完整且合法。
    与原 runner 一样，本函数在成功校验后实际 load_state_dict，不执行更新。
    """
    _require(type(step) is int and step >= 0, '全局更新计数必须为非负整数')
    parameters = list(parameters)
    _require(all(isinstance(item, (list, tuple)) and len(item) == 2
                 and isinstance(item[0], str) and isinstance(item[1], nn.Parameter) for item in parameters),
             '全局具名参数表无效')
    names = {id(parameter): name for name, parameter in parameters}
    _require(len(names) == len(parameters) and len(set(names.values())) == len(parameters), '全局参数表重复')
    _require(all(parameter.requires_grad for _, parameter in parameters), '全局表包含冻结参数')
    if isinstance(optimizer, ChainedOptimizer):
        _require(isinstance(saved, dict) and set(saved) == {'state', 'param_groups', 'optimizers', 'chain'},
                 '链式状态结构无效，不能把 AdamW 状态直接加载为 Muon')
        contract = saved['chain']
        expected = optimizer.state_dict()['chain']
        _require(isinstance(contract, dict) and set(contract) == set(expected)
                 and type(contract['version']) is int and contract['version'] == 1
                 and type(contract['completed_steps']) is int and contract['completed_steps'] == step
                 and contract['classes'] == expected['classes'], '链式版本/类别/更新计数不符')
        outer = _groups({'state': saved['state'], 'param_groups': saved['param_groups']}, optimizer, names, 'chain')
        _require(saved['state'] == {}, '外层不应持有子优化器状态')
        children = saved['optimizers']
        _require(isinstance(children, list) and len(children) == len(optimizer.optimizers)
                 and isinstance(contract['initialized'], list)
                 and len(contract['initialized']) == len(children), '子优化器数量不符')
        owned = set()
        for index, (child, child_saved) in enumerate(zip(optimizer.optimizers, children)):
            _require(isinstance(child, (Muon, torch.optim.AdamW)), '未知子优化器实现')
            mapping = _groups(child_saved, child, names, f'child{index}')
            initialized = contract['initialized'][index]
            _require(isinstance(initialized, list) and all(type(i) is int for i in initialized)
                     and initialized == sorted(child_saved['state']), f'child{index} 已初始化槽清单不符')
            identifiers = {id(parameter) for _, parameter in mapping.values()}
            _require(not owned.intersection(identifiers), '子优化器重复更新同一参数')
            owned.update(identifiers)
            _slots(child_saved, child, mapping, step, f'child{index}')
        _require(owned == set(names), '子优化器未完整覆盖全局可训练参数')
        _require({id(parameter) for _, parameter in outer.values()} == set(names), '外层参数覆盖不完整')
    elif isinstance(optimizer, (torch.optim.AdamW, Muon)):
        mapping = _groups(saved, optimizer, names, type(optimizer).__name__)
        _require({id(parameter) for _, parameter in mapping.values()} == set(names), '参数覆盖不完整')
        _slots(saved, optimizer, mapping, step, type(optimizer).__name__)
    else:
        raise CheckpointError('不支持校验的优化器类别')
    # 所有结构/数值检查已完成；保留防御性回滚，避免底层加载异常部分污染对象。
    previous = deepcopy(optimizer.state_dict())
    try:
        optimizer.load_state_dict(saved)
    except Exception as exc:
        optimizer.load_state_dict(previous)
        raise CheckpointError(f'优化器状态实际加载失败：{exc}') from exc


__all__ = ['MUON_CLASS', 'build_optimizer', 'validate_optimizer_state',
           'learning_rate_for_update', 'optimizer_routing_report']
