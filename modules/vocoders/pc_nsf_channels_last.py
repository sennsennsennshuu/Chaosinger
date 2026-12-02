"""原冻结一维卷积的 H=1 二维 channels_last 候选，不自动接入训练。

空间维的卷积公式、参数、精度均不改变；[B,C,T] 返回值保留通道紧邻的
stride，后续逐元素运算可继续传递该布局，不必每层来回转置。
"""
from __future__ import annotations

from contextlib import contextmanager
from types import MethodType
from weakref import WeakKeyDictionary

import torch
from torch import nn
from torch.nn import functional as F


_WEIGHTS = WeakKeyDictionary()


def _add(stats, name):
    if stats is not None:
        stats[name] = stats.get(name, 0) + 1


def _validate_layer(layer):
    """未知子类/重参数化/边界不可悄悄解释成另一套数学。"""
    if type(layer) not in (nn.Conv1d, nn.ConvTranspose1d):
        raise TypeError('channels_last 仅支持原 Conv1d/ConvTranspose1d')
    if layer.weight.requires_grad or (layer.bias is not None and layer.bias.requires_grad):
        raise ValueError('channels_last 要求 weight/bias 全部冻结')
    if layer.padding_mode != 'zeros' or isinstance(layer.padding, str):
        raise ValueError('channels_last 仅支持显式整数零 padding')
    if (layer._forward_pre_hooks or hasattr(layer, 'weight_g')
            or hasattr(layer, 'weight_v') or hasattr(layer, 'parametrizations')):
        raise ValueError('channels_last 不支持重参数化及 forward_pre_hook')
    for name in ('stride', 'padding', 'dilation', 'kernel_size'):
        value = getattr(layer, name)
        if not isinstance(value, tuple) or len(value) != 1 or not isinstance(value[0], int):
            raise ValueError(f'channels_last 不支持未知 {name}')


def _weight_2d(layer, stats):
    """缓存只拥有冻结权重副本；原权重对象/版本/地址/布局变化时重新生成。"""
    weight = layer.weight
    key = (id(weight), weight._version, weight.data_ptr(), tuple(weight.shape),
           tuple(weight.stride()), weight.dtype, weight.device)
    cached = _WEIGHTS.get(layer)
    if cached is None or cached[0] != key:
        value = weight.detach().unsqueeze(2).contiguous(memory_format=torch.channels_last)
        _WEIGHTS[layer] = (key, value)
        _add(stats, 'weight_cache_misses')
        return value
    _add(stats, 'weight_cache_hits')
    return cached[1]


def conv_channels_last(layer, x, *, stats=None):
    """用原 F.conv2d/conv_transpose2d 的 H=1 公式执行冻结原一维层。

    不改变全局 cuDNN/TF32/deterministic，不含近似或 dtype 转换。调用方
    必须在目标设备通过原波形/VJP门槛后才采用；本文件不默认热开。
    """
    _validate_layer(layer)
    if (not isinstance(x, torch.Tensor) or x.ndim != 3 or x.layout != torch.strided
            or not x.is_floating_point()):
        raise ValueError('channels_last 输入必须为 strided 实浮点 [B,C,T]')
    if x.dtype != layer.weight.dtype or x.device != layer.weight.device:
        raise ValueError('channels_last 输入与权重 dtype/device 必须一致')
    if torch.is_autocast_enabled(x.device.type):
        raise ValueError('channels_last 冻结声码器必须关闭 autocast')
    x2 = x.unsqueeze(2)
    if x2.is_contiguous(memory_format=torch.channels_last):
        _add(stats, 'input_layout_reused')
    else:
        x2 = x2.contiguous(memory_format=torch.channels_last)
        _add(stats, 'input_reformats')
    weight = _weight_2d(layer, stats)
    stride, padding, dilation = (1, layer.stride[0]), (0, layer.padding[0]), (1, layer.dilation[0])
    if type(layer) is nn.ConvTranspose1d:
        result = F.conv_transpose2d(x2, weight, layer.bias, stride, padding,
                                    (0, layer.output_padding[0]), layer.groups, dilation)
        _add(stats, 'conv_transpose2d_calls')
    else:
        result = F.conv2d(x2, weight, layer.bias, stride, padding, dilation, layer.groups)
        _add(stats, 'conv2d_calls')
    _add(stats, 'conv_calls')
    # squeeze 是视图，不调用 contiguous 退回 NCL。
    return result.squeeze(2)


@contextmanager
def channels_last_context(module, *, stats=None):
    """隔离单调用者临时替换原实例各卷积，保留原 generator 与 wrapper 检查。

    不改类/全局函数或权重；退出（含异常）恢复原实例。禁止与同一个
    generator 的其它调用并发；主线程只可在独占测量/合法续接点使用。
    """
    layers = [m for m in module.modules() if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d))]
    if getattr(module, 'noise_sigma', None) not in (None, 0, 0.):
        raise ValueError('channels_last 作用域只支持确定性无噪声生成器')
    for layer in layers:
        _validate_layer(layer)
        if 'forward' in layer.__dict__:
            raise ValueError('channels_last 不覆盖已有实例 forward 或嵌套作用域')
    changed = []
    try:
        for layer in layers:
            def forward(current, x):
                return conv_channels_last(current, x, stats=stats)
            layer.forward = MethodType(forward, layer)
            changed.append(layer)
        yield module
    finally:
        for layer in reversed(changed):
            del layer.forward


def clear_channels_last_cache():
    """仅释放本候选权重缓存；调用者负责没有并行前向。"""
    _WEIGHTS.clear()
