"""将互不重叠的 Muon/AdamW 参数接入同一次更新和同一调度器。

来源：openvpi/diffsinger 的 modules/optimizer/chained_optimizer.py（Apache-2.0）。
保留其外层统一学习率与顺序更新语义，并修正空分支、增量参数组及恢复时
修改输入状态字典的问题。状态仍是可由 weights_only=True 读取的普通容器。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import Tensor
from torch.optim import Optimizer


@dataclass(frozen=True)
class OptimizerSpec:
    """按顺序选择参数；最后一个无过滤条件的规格负责接收剩余参数。"""

    class_type: type[Optimizer]
    init_args: dict[str, Any]
    param_filter: Callable[[Tensor], bool] | None


class ChainedOptimizer(Optimizer):
    """外层参数保持模型原序，子优化器仅负责各自被分配的参数。

    AMP 在外层完整参数集合上检查/反缩放一次；只有成功更新时才调用本类
    step，因此同一次更新不会把子优化器误当成多个全局步。
    """

    def __init__(self, params, optimizer_specs: list[OptimizerSpec], lr: float,
                 weight_decay: float = 0.,
                 optimizer_selection_callback: Callable[[Tensor, int], None] | None = None):
        if not optimizer_specs:
            raise ValueError('链式优化器至少需要一个分支')
        self.optimizer_specs = optimizer_specs
        self.optimizer_selection_callback = optimizer_selection_callback
        self.optimizers: list[Optimizer] = []
        self.completed_steps = 0
        self._building = True
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))
        self._building = False
        # 一次构造每个子优化器，不能因某一分支没有参数而实例化空优化器。
        children: dict[int, list[dict[str, Any]]] = {}
        assignments: list[list[tuple[int, int]]] = []
        for group in self.param_groups:
            routes = []
            for index, selected in self._split(group).items():
                child_groups = children.setdefault(index, [])
                routes.append((index, len(child_groups)))
                child_groups.append(self._child_group(group, selected))
            assignments.append(routes)
        self._spec_to_child: dict[int, int] = {}
        for index, spec in enumerate(self.optimizer_specs):
            if index not in children:
                continue
            settings = dict(lr=lr, weight_decay=weight_decay)
            settings.update(spec.init_args)
            self._spec_to_child[index] = len(self.optimizers)
            self.optimizers.append(spec.class_type(children[index], **settings))
            # 参数组携带的公共值不能盖过该分支显式指定的超参数。
            for child_group in self.optimizers[-1].param_groups:
                child_group.update(spec.init_args)
        for group, routes in zip(self.param_groups, assignments):
            group['optimizer_and_param_group_indices'] = tuple(
                (self._spec_to_child[index], child_group) for index, child_group in routes)

    def _split(self, group: dict[str, Any]) -> dict[int, list[Tensor]]:
        selected: dict[int, list[Tensor]] = {}
        for parameter in group['params']:
            for index, spec in enumerate(self.optimizer_specs):
                if spec.param_filter is None or spec.param_filter(parameter):
                    selected.setdefault(index, []).append(parameter)
                    if self.optimizer_selection_callback is not None:
                        self.optimizer_selection_callback(parameter, index)
                    break
            else:
                raise ValueError('存在没有分配到任何优化器的参数')
        return selected

    @staticmethod
    def _child_group(group: dict[str, Any], selected: list[Tensor]) -> dict[str, Any]:
        # 子分支有自己的 weight_decay；除调度 lr 外，不把外层参数覆盖进去。
        result = {'params': selected, 'lr': group['lr']}
        if 'param_names' in group:
            names = {id(parameter): name for parameter, name in zip(group['params'], group['param_names'])}
            result['param_names'] = [names[id(parameter)] for parameter in selected]
        return result

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """支持后续解冻的显式增组；不允许已有参数在两个组中重复更新。"""
        group = dict(param_group)
        group['params'] = list(group['params'])
        existing = {id(parameter) for old in self.param_groups for parameter in old['params']}
        identifiers = [id(parameter) for parameter in group['params']]
        if len(identifiers) != len(set(identifiers)) or existing.intersection(identifiers):
            raise ValueError('链式优化器不能重复分配同一个参数')
        if 'param_names' in group and len(group['param_names']) != len(identifiers):
            raise ValueError('param_names 与参数数量不匹配')
        if self._building:
            super().add_param_group(group)
            return
        # 先验证分配再修改外层，避免不完整参数组污染当前优化器。
        group.setdefault('lr', self.defaults['lr'])
        group.setdefault('weight_decay', self.defaults['weight_decay'])
        assignments = self._split(group)
        routes = []
        for spec_index, selected in assignments.items():
            spec = self.optimizer_specs[spec_index]
            child_group = self._child_group(group, selected)
            child_group.update(spec.init_args)
            if spec_index not in self._spec_to_child:
                self._spec_to_child[spec_index] = len(self.optimizers)
                settings = dict(self.defaults)
                settings.update(spec.init_args)
                self.optimizers.append(spec.class_type([child_group], **settings))
                child_index, group_index = self._spec_to_child[spec_index], 0
            else:
                child_index = self._spec_to_child[spec_index]
                child = self.optimizers[child_index]
                group_index = len(child.param_groups)
                child.add_param_group(child_group)
            routes.append((child_index, group_index))
        group['optimizer_and_param_group_indices'] = tuple(routes)
        super().add_param_group(group)

    def state_dict(self) -> dict[str, Any]:
        result = super().state_dict()
        result['optimizers'] = [child.state_dict() for child in self.optimizers]
        result['chain'] = {
            'version': 1, 'completed_steps': self.completed_steps,
            'classes': [f'{type(child).__module__}.{type(child).__qualname__}' for child in self.optimizers],
            # 冗余记录实际初始化的状态槽，删除单个完整槽也可在恢复时被发现。
            'initialized': [sorted(child.state_dict()['state']) for child in self.optimizers],
        }
        return result

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """恢复不 pop 调用者的字典；完整数值门槛由训练入口预检负责。"""
        if (not isinstance(state_dict, dict)
                or set(state_dict) != {'state', 'param_groups', 'optimizers', 'chain'}):
            raise ValueError('链式优化器状态结构无效')
        contract = state_dict['chain']
        expected = self.state_dict()['chain']
        if (not isinstance(contract, dict) or set(contract) != set(expected)
                or contract['version'] != 1 or contract['classes'] != expected['classes']
                or type(contract['completed_steps']) is not int or contract['completed_steps'] < 0
                or not isinstance(state_dict['optimizers'], list)
                or len(state_dict['optimizers']) != len(self.optimizers)):
            raise ValueError('链式优化器分支或版本不匹配')
        saved = deepcopy(state_dict)
        # 标准 Optimizer 的外层 state 为空；动量属于互斥的子优化器。
        super().load_state_dict({'state': saved['state'], 'param_groups': saved['param_groups']})
        for optimizer, child_state in zip(self.optimizers, saved['optimizers']):
            optimizer.load_state_dict(child_state)
        self.completed_steps = saved['chain']['completed_steps']

    def zero_grad(self, set_to_none: bool = True) -> None:
        # 直接在外层完整集合清零，包含每个分支且只遍历一次。
        super().zero_grad(set_to_none=set_to_none)

    def _copy_lr_to_optimizers(self) -> None:
        for group in self.param_groups:
            for optimizer_index, group_index in group['optimizer_and_param_group_indices']:
                self.optimizers[optimizer_index].param_groups[group_index]['lr'] = group['lr']

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._copy_lr_to_optimizers()
        for optimizer in self.optimizers:
            optimizer.step()
        self.completed_steps += 1
        return loss
