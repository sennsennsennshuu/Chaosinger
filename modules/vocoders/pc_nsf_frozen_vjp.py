"""冻结卷积的一阶输入 VJP 候选；不保存前向激活、不改变原卷积数学。

仅支持未重参数化、零边界的原 Conv1d/ConvTranspose1d，且权重和偏置
全部冻结。普通模型不自动启用本文件；未知私有算子 schema 必须拒绝。
"""
from __future__ import annotations

from contextlib import contextmanager
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.autograd.function import once_differentiable


_SCHEMA = (
    ('grad_output', 'Tensor'), ('input', 'Tensor'), ('weight', 'Tensor'),
    ('bias_sizes', 'Optional[List[int]]'), ('stride', 'List[int]'),
    ('padding', 'List[int]'), ('dilation', 'List[int]'), ('transposed', 'bool'),
    ('output_padding', 'List[int]'), ('groups', 'int'), ('output_mask', 'List[bool]'),
)


def _check_backward_schema(op=None):
    """私有 ATen API 必须与已实查的 11 参数/3 输出精确匹配，禁止猜调用。"""
    if op is None:
        op = torch.ops.aten.convolution_backward.default
    try:
        actual = tuple((a.name, str(a.type)) for a in op._schema.arguments)
        outputs = tuple(str(r.type) for r in op._schema.returns)
    except (AttributeError, TypeError) as error:
        raise RuntimeError('未知 convolution_backward schema；拒绝冻结输入 VJP') from error
    if actual != _SCHEMA or outputs != ('Tensor', 'Tensor', 'Tensor'):
        raise RuntimeError('未知 convolution_backward schema；拒绝冻结输入 VJP')
    return op


def _validate_conv(layer, x):
    """只接受可准确描述边界/布局的原冻结层，不能误用于权重训练。"""
    if type(layer) not in (nn.Conv1d, nn.ConvTranspose1d):
        raise TypeError('冻结输入 VJP 只支持原 Conv1d/ConvTranspose1d')
    if layer.weight.requires_grad or (layer.bias is not None and layer.bias.requires_grad):
        raise ValueError('冻结输入 VJP 要求 weight 和 bias 全部冻结')
    if layer.padding_mode != 'zeros' or isinstance(layer.padding, str):
        raise ValueError('冻结输入 VJP 仅支持显式整数零 padding')
    if hasattr(layer, 'weight_g') or hasattr(layer, 'weight_v') or layer._forward_pre_hooks:
        raise ValueError('冻结输入 VJP 不支持重参数化或 forward_pre_hook')
    if (not isinstance(x, torch.Tensor) or x.ndim != 3 or x.layout != torch.strided
            or not x.is_floating_point()):
        raise ValueError('冻结输入 VJP 要求 strided 实浮点 [B,C,T] 输入')
    if x.dtype != layer.weight.dtype or x.device != layer.weight.device:
        raise ValueError('冻结输入 VJP 要求输入与权重 dtype/device 一致')
    # PCNSF 原入口已禁用 autocast；不在此暗自改变混合精度语义。
    if torch.is_autocast_enabled(x.device.type):
        raise ValueError('冻结输入 VJP 作用域内必须关闭 autocast')


class FrozenConvInput(torch.autograd.Function):
    """仅保留冻结 weight 引用及输入元数据，真实计算原卷积的一阶输入 VJP。"""

    @staticmethod
    def forward(ctx, x, weight, bias, layer):
        _validate_conv(layer, x)
        ctx.backward_op = _check_backward_schema()
        ctx.save_for_backward(weight)
        ctx.input_meta = (tuple(x.shape), tuple(x.stride()), x.device, x.dtype)
        ctx.conv_meta = (tuple(layer.stride), tuple(layer.padding), tuple(layer.dilation),
                         type(layer) is nn.ConvTranspose1d,
                         tuple(layer.output_padding) if type(layer) is nn.ConvTranspose1d else (0,),
                         layer.groups)
        # Function.forward 原生处于 no_grad；原层算子仅计算一次，不保存内部输入。
        # 不调用可能被隔离 context 替换的实例 forward，避免递归与公式镜像。
        return type(layer).forward(layer, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        weight, = ctx.saved_tensors
        if weight.requires_grad:
            raise ValueError('冻结输入 VJP 的权重在前后向之间变为可训练')
        shape, strides, device, dtype = ctx.input_meta
        stride, padding, dilation, transposed, output_padding, groups = ctx.conv_meta
        # 只请求 grad_input，卷积的该项不读取输入值；空布局张量仅提供形状/stride。
        # 这仍会在 backward 临时申请布局大小，不能误称整个训练峰值已降到某值。
        placeholder = torch.empty_strided(shape, strides, device=device, dtype=dtype)
        grad_input = ctx.backward_op(grad_output, placeholder, weight, None,
                                    stride, padding, dilation, transposed,
                                    output_padding, groups, (True, False, False))[0]
        return grad_input, None, None, None


def frozen_conv(layer, x):
    """保持原层 forward，精简冻结层输入 VJP 的保存状态；不修改 layer。"""
    _validate_conv(layer, x)
    return FrozenConvInput.apply(x, layer.weight, layer.bias, layer)


class _FrozenLeakyInput(torch.autograd.Function):
    """保存正号 bool 掩码；零（包括负零）沿原负半轴导数处理。"""

    @staticmethod
    def forward(ctx, x, slope):
        ctx.slope = slope
        ctx.save_for_backward(x > 0)
        return F.leaky_relu(x, negative_slope=slope, inplace=False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        positive, = ctx.saved_tensors
        return torch.where(positive, grad_output, grad_output * ctx.slope), None


def frozen_leaky_relu(x, slope=0.01):
    """原非 inplace LeakyReLU；是否可采用须经过目标 dtype 的逐位门禁。"""
    if not isinstance(x, torch.Tensor) or not x.is_floating_point() or x.layout != torch.strided:
        raise TypeError('冻结 LeakyReLU 要求 strided 实浮点张量')
    if isinstance(slope, bool) or not isinstance(slope, (float, int)) or not math.isfinite(slope):
        raise ValueError('冻结 LeakyReLU 的 slope 必须为有限实数')
    return _FrozenLeakyInput.apply(x, float(slope))


@contextmanager
def frozen_conv_context(module):
    """仅供隔离单调用者把原 generator 的卷积切换为本候选，退出完整恢复。

    不修改类/全局 F，也不替换原 generator 或任何权重；functional LeakyReLU
    保持原实现。不能在同一个 module 正被其它线程调用时进入本隔离作用域。
    packed 可直接调用 frozen_conv/frozen_leaky_relu，不需要此实例接线 helper。
    """
    layers = [layer for layer in module.modules() if type(layer) in (nn.Conv1d, nn.ConvTranspose1d)]
    for layer in layers:
        if 'forward' in layer.__dict__:
            raise ValueError('冻结卷积 context 不覆盖已有实例 forward 或嵌套作用域')
        if layer.weight.requires_grad or (layer.bias is not None and layer.bias.requires_grad):
            raise ValueError('冻结输入 VJP 要求 weight 和 bias 全部冻结')
    changed = []
    try:
        for layer in layers:
            layer.forward = MethodType(lambda current, x: frozen_conv(current, x), layer)
            changed.append(layer)
        yield module
    finally:
        for layer in reversed(changed):
            del layer.forward