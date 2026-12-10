"""自定义 Muon / Gram Newton–Schulz 与 AdamW 联合优化。

来源：openvpi/diffsinger 同名模块（Apache-2.0），本文件包含改编；保留其 float32
归一化、float16 迭代、momentum lerp、Nesterov 及按矩阵尺寸缩放语义。
这里没有使用 torch.optim.Muon，也没有替换为它的归一化/缩放约定。
原始 Muon: https://kellerjordan.github.io/posts/muon/
Gram Newton–Schulz: https://dao-ailab.github.io/blog/2026/gram-newton-schulz/
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .chained_optimizer import ChainedOptimizer, OptimizerSpec
from .adamw import DeviceAwareAdamW


class AdamWLinear(nn.Linear):
    """仅标记本层交给 AdamW；不改变已有初始化，也不改模型权重名称。"""

    optimizer_type = 'adamw'


class AdamWConv1d(nn.Conv1d):
    """卷积输出头的显式 AdamW 标记；与 DS 的参数分流规则相同。"""

    optimizer_type = 'adamw'


def _check_iteration(matrix: Tensor, steps: int) -> None:
    if matrix.ndim != 3 or not matrix.is_floating_point() or matrix.is_complex():
        raise ValueError('Newton–Schulz 输入必须是三维实数浮点矩阵批')
    if type(steps) is not int or steps < 1:
        raise ValueError('ns_steps 必须是正整数')


def zeropower_via_newtonschulz5(G: Tensor, steps: int) -> Tensor:
    """保留 DS 标准五次 Newton–Schulz 分支，便于独立数值对照。"""
    _check_iteration(G, steps)
    a, b, c = 3.4445, -4.7750, 2.0315
    X = F.normalize(G.to(torch.float32), p=2., dim=(-2, -1), eps=1e-7).to(torch.float16)
    if X.size(-2) < X.size(-1):
        for _ in range(steps):
            A = torch.bmm(X, X.mT)
            A = torch.baddbmm(A, A, A, beta=b, alpha=c)
            X = torch.baddbmm(X, A, X, beta=a, alpha=1)
    else:
        for _ in range(steps):
            A = torch.bmm(X.mT, X)
            A = torch.baddbmm(A, A, A, beta=b, alpha=c)
            X = torch.baddbmm(X, X, A, beta=a, alpha=1)
    return X


def gram_newton_schulz(G: Tensor, steps: int) -> Tensor:
    """在较小 Gram 矩阵上迭代；第 2 次索引处重置，与本机 DS 逐运算一致。"""
    _check_iteration(G, steps)
    reset_iterations = [2]
    original_shape, dtype = G.shape, G.dtype
    X = F.normalize(G.to(torch.float32), p=2., dim=(-2, -1), eps=1e-7)
    should_transpose = X.size(-2) > X.size(-1)
    if should_transpose:
        X = X.mT
    X = X.to(torch.float16)
    a, b, c = 3.4445, -4.7750, 2.0315
    if X.size(-2) != X.size(-1):
        R = torch.bmm(X, X.mT)
        Q = None
        for i in range(steps):
            if i in reset_iterations and i != 0:
                X = torch.bmm(Q, X)
                R = torch.bmm(X, X.mT)
                Q = None
            Z = torch.baddbmm(R, R, R, beta=b, alpha=c)
            if i != 0 and i not in reset_iterations:
                Q = torch.baddbmm(Q, Q, Z, beta=a, alpha=1.)
            else:
                Q = Z.clone()
                Q.diagonal(dim1=-2, dim2=-1).add_(a)
            if i < steps - 1 and (i + 1) not in reset_iterations:
                RZ = torch.baddbmm(R, R, Z, beta=a, alpha=1.)
                R = torch.baddbmm(RZ, Z, RZ, beta=a, alpha=1.)
        X = torch.bmm(Q, X) if not should_transpose else torch.bmm(X.mT, Q)
    else:
        for _ in range(steps):
            A = torch.bmm(X, X.mT)
            B = torch.baddbmm(A, A, A, beta=b, alpha=c)
            X = torch.baddbmm(X, B, X, beta=a, alpha=1.)
    return X.to(dtype).view(original_shape)


class Muon(torch.optim.Optimizer):
    """同形状参数成组执行 DS 的 Gram Muon，附带可验证的局部更新计数。"""

    def __init__(self, params, lr: float = 8e-5, weight_decay: float = .1,
                 momentum: float = .95, nesterov: bool = True, ns_steps: int = 5):
        for name, value in [('lr', lr), ('weight_decay', weight_decay), ('momentum', momentum)]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'Muon.{name} 必须是有限数')
        if lr < 0 or weight_decay < 0 or not 0 <= momentum < 1:
            raise ValueError('Muon 的学习率/衰减必须非负，momentum 必须位于 [0,1)')
        if type(nesterov) is not bool or type(ns_steps) is not int or ns_steps < 1:
            raise ValueError('nesterov 必须是布尔值，ns_steps 必须是正整数')
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                                      nesterov=nesterov, ns_steps=ns_steps))
        for group in self.param_groups:
            for parameter in group['params']:
                if parameter.ndim != 2 or not parameter.is_floating_point() or parameter.is_complex():
                    raise ValueError('Muon 只能更新内部二维实数浮点矩阵')

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # 先统一检查不支持的稀疏梯度，避免前面参数已更新、后面才报错。
        if any(p.grad is not None and p.grad.layout != torch.strided
               for group in self.param_groups for p in group['params']):
            raise ValueError('Muon 不支持稀疏梯度')
        for group in self.param_groups:
            shape_groups = {}
            for p in (p for p in group['params'] if p.grad is not None):
                g = p.grad
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(g)
                    state['step'] = torch.tensor(0, dtype=torch.int64)
                state['step'].add_(1)
                entry = shape_groups.setdefault((p.shape, p.device, p.dtype),
                                                {'params': [], 'grads': [], 'buffers': []})
                entry['params'].append(p)
                entry['grads'].append(g)
                entry['buffers'].append(state['momentum_buffer'])
            for entry in shape_groups.values():
                p, g, buf, momentum = entry['params'], entry['grads'], entry['buffers'], group['momentum']
                torch._foreach_lerp_(buf, g, 1 - momentum)
                if group['nesterov']:
                    # DS 本身原地更新梯度；保留该行为以保证同权重/同梯度数值对照。
                    torch._foreach_lerp_(g, buf, momentum)
                    stacked = torch.stack(g)
                else:
                    stacked = torch.stack(buf)
                original_shape = stacked.shape
                if stacked.ndim >= 4:
                    stacked = stacked.view(stacked.size(0), stacked.size(1), -1)
                update = gram_newton_schulz(stacked, group['ns_steps'])
                if group['weight_decay'] > 0:
                    torch._foreach_mul_(p, 1 - group['lr'] * group['weight_decay'])
                torch._foreach_add_(p, update.view(original_shape).unbind(0),
                                    alpha=-group['lr'] * max(update[0].size()) ** .5)
        return loss


def mark_adamw(module: nn.Module) -> nn.Module:
    """显式标记整个输出头容器，包含其内部隐藏层；返回原模块便于构造器内调用。

    例如 self.duration = mark_adamw(nn.Sequential(...))。不能根据 duration、mel、
    flow 等名称子串推断用途；主干中同名/相似名模块完全不受此标记影响。
    """
    if not isinstance(module, nn.Module):
        raise TypeError('mark_adamw 只接受 nn.Module')
    module.optimizer_type = 'adamw'
    return module


_NORMALIZATION_TYPES = (
    nn.LayerNorm, nn.RMSNorm, nn.GroupNorm,
    nn.modules.batchnorm._NormBase,
)


def get_params_for_muon(model: nn.Module, *, adamw_module_names: Iterable[str] = (),
                        include_frozen: bool = False) -> list[nn.Parameter]:
    """只把内部二维矩阵分给 Muon；其余参数及显式输出头均属于 AdamW。

    include_frozen 只供构建器预登记后续解冻路由，不把冻结参数加入优化器。
    归一化参数可以是多维 LayerNorm，不能只检查 ndim==1。共享参数只要任一
    所有者为嵌入、归一化或显式输出头，就整体归 AdamW。模块名称仅允许完整
    匹配调用方传入的显式清单，绝不做子串、后缀或正则猜测。
    """
    if type(include_frozen) is not bool:
        raise ValueError('include_frozen 必须是布尔值')
    if isinstance(adamw_module_names, (str, bytes)):
        raise ValueError('adamw_module_names 必须为完整模块名列表，不能是单个字符串')
    excluded = set(adamw_module_names)
    if any(not isinstance(name, str) for name in excluded):
        raise ValueError('AdamW 模块名称必须为字符串')
    # 保留共享模块的全部别名，否则按完整名称传入的第二个所有者会被漏查。
    modules = dict(model.named_modules(remove_duplicate=False))
    missing = excluded - set(modules)
    if missing:
        raise ValueError(f'AdamW 输出头不存在: {sorted(missing)}')
    adam_ids = set()
    for name, module in modules.items():
        role = getattr(module, 'optimizer_type', None)
        if role not in (None, 'adamw', 'muon'):
            raise ValueError(f'模块 {name!r} 的 optimizer_type 无效：{role!r}')
        if (isinstance(module, (nn.Embedding, nn.EmbeddingBag, *_NORMALIZATION_TYPES))
                or name in excluded or role == 'adamw'):
            adam_ids.update(id(parameter) for parameter in module.parameters())
    return [parameter for parameter in model.parameters()
            if (parameter.requires_grad or include_frozen) and parameter.ndim == 2 and id(parameter) not in adam_ids]


def adamw_args_for_device(parameters, arguments):
    """保留请求配置，仅为本次实际参数集合选择安全的 AdamW 执行后端。

    原生 fused 只在全部待更新参数位于 CUDA 时启用；CPU、meta 审计及混合
    设备自动回退到原非 fused 路径。返回副本，不改调用者配置、参数次序、
    超参数或断点字段，严格恢复仍比较实际构建出的完整参数组。
    """
    result = dict(arguments)
    if result.get('fused') and result.get('foreach'):
        raise ValueError('AdamW foreach 与 fused 不能同时启用')
    if result.get('fused') and any(parameter.device.type != 'cuda' for parameter in parameters):
        result['fused'] = False
    return result


class Muon_AdamW(ChainedOptimizer):
    """DS 风格联合优化；冻结教师永不进入任一子优化器。"""

    def __init__(self, model: nn.Module, lr: float = 8e-5, weight_decay: float = 0.,
                 muon_args: dict | None = None, adamw_args: dict | None = None,
                 verbose: bool = False, *, adamw_module_names: Iterable[str] = ()):
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        if not named:
            raise ValueError('没有可训练参数')
        muon_ids = {id(p) for p in get_params_for_muon(
            model, adamw_module_names=adamw_module_names, include_frozen=True)}
        # 只检查精确分流后的 AdamW 参数，不因 Muon 分支的设备改变后端选择。
        adam_parameters = [parameter for _, parameter in named if id(parameter) not in muon_ids]
        adam_settings = adamw_args_for_device(adam_parameters, adamw_args or {})
        specs = [OptimizerSpec(Muon, dict(muon_args or {}), lambda p: id(p) in muon_ids),
                 OptimizerSpec(DeviceAwareAdamW, adam_settings, None)]
        callback = (lambda p, index: print(f'优化器分流: shape={tuple(p.shape)}, branch={index}')) if verbose else None
        super().__init__([{'params': [p for _, p in named], 'param_names': [name for name, _ in named]}],
                         specs, lr, weight_decay, callback)
