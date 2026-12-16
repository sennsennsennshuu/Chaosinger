"""训练实例专用的整句 Heun 积分；不改推理类、模型参数、噪声来源或状态字典。"""
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint

from training.var_packed import _Layout


def packed_integrate(self, coarse, hidden, code, mask, noise, steps=8):
    """一次建立真实帧映射，16 次速度求值都只操作有效帧，最后再恢复原始位置。

    flow.training_loss 使用另一条只求一次速度的路径。这里不能直接改写 velocity：
    它还被普通流程和导出调用，且其中的 mask 可能有内部空洞。
    """
    layers = self.sequence.layers
    if (type(steps) is not int or steps < 1 or noise.shape != coarse.shape or not len(layers)
            or torch.onnx.is_in_onnx_export() or torch.jit.is_tracing()
            or (coarse.is_cuda and (not torch.is_autocast_enabled('cuda')
                                    or torch.get_autocast_dtype('cuda') != torch.bfloat16))
            or mask.ndim != 2 or mask.dtype != torch.bool or not mask.numel()
            or not (mask[:, 0].all() & ~(mask[:, 1:] & ~mask[:, :-1]).any())):
        # 句内缺失处的卷积边界不能消失。保留原始实现的输入校验及报错语义。
        return self._aco_dense_integrate(coarse, hidden, code, mask, noise, steps)

    dtype = (torch.get_autocast_dtype(hidden.device.type)
             if torch.is_autocast_enabled(hidden.device.type) else hidden.dtype)
    layout = _Layout(mask, layers[0].depthwise.padding[0], layers[0].attention, dtype)

    def gather(x):
        return x.flatten(0, 1).index_select(0, layout.flat)

    mel = gather(coarse)
    current = torch.lerp(gather(noise).to(mel), mel, self.t0)
    condition = gather(code)
    features = gather(hidden)
    projected = self.coarse(mel)
    delta = (1. - self.t0) / steps
    # 与原实现相同：第一个时刻由 Python 计算后转 FP32，第二个在 FP32 上加 delta。
    # 所有句子共用时刻，时间网络只投影一次；不能 detach，参数仍接收所有时刻的梯度。
    starts = torch.tensor([self.t0 + i * delta for i in range(steps)],
                          device=mel.device, dtype=torch.float32)
    times = self.time(torch.stack((starts, starts + delta), dim=1).flatten())
    graphs = getattr(self, '_aco_graphs', None)
    stack = None
    if (graphs is not None and self.training and torch.is_grad_enabled()
            and coarse.is_cuda and dtype == torch.bfloat16):
        stack = graphs.for_plan(layers, layout, condition)

    def velocity(x, embedding):
        # 保留原始加法顺序，避免把两项 BF16 投影改成预先与 FP32 残差相加。
        x = self.input(x) + projected + features + embedding
        if stack is not None:
            return self.output(stack(x))
        for layer in layers:
            x = layout.block(layer, x, condition)
        return self.output(x)

    def heun(x, start, end):
        first = velocity(x, start)
        last = velocity(x + delta * first, end)
        return x + .5 * delta * (first + last)

    # 预算按层和宽度折算为 384d、21 层等价帧。超出部分整步重算，绝不切断反传。
    keep = self._aco_endpoint_limit * 21 * 384 // (2 * len(layers) * features.numel())
    recompute = stack is None and self.training and self.use_checkpoint and torch.is_grad_enabled()
    for i in range(steps):
        args = current, times[2*i], times[2*i+1]
        current = (checkpoint(heun, *args, use_reentrant=False, preserve_rng_state=True)
                   if recompute and i >= keep else heun(*args))
    result = current.new_zeros(mask.numel(), current.shape[-1])
    return result.index_copy_(0, layout.flat, current).view_as(coarse)


def install_endpoint(flow, *, limit):
    """只在 Trainer 持有的 Flow 实例上替换积分，允许同一实例按显存调整重算预算。"""
    if type(limit) is not int or limit < 0:
        raise ValueError('终点激活预算必须为非负整数')
    if not hasattr(flow, '_aco_dense_integrate'):
        flow._aco_dense_integrate = flow.integrate
        flow.integrate = MethodType(packed_integrate, flow)
    flow._aco_endpoint_limit = limit
