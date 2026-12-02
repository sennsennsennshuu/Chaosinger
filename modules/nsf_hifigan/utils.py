"""NSF 卷积初始化与 padding；不引入绘图、训练框架或设备探测。"""

import torch


def init_weights(module, mean=0.0, std=0.01):
    """只初始化卷积权重；使用 no_grad 避免通过 .data 绕过自动求导检查。"""
    if "Conv" in module.__class__.__name__:
        with torch.no_grad():
            module.weight.normal_(mean, std)


def get_padding(kernel_size, dilation=1):
    """奇数卷积核的对称 padding，与原始生成器的长度约定一致。"""
    return int((kernel_size * dilation - dilation) / 2)
