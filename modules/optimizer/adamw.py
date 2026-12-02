"""保持官方 AdamW 数值更新，按参数设备约束图捕获健康检查。"""
from __future__ import annotations

import torch


class DeviceAwareAdamW(torch.optim.AdamW):
    """CPU 参数不应为了检查 CUDA graph 而创建 CUDA 上下文。

    当前 Torch 的检查经全局 accelerator.current_stream() 查询设备；机器装有
    CUDA 时，纯 CPU 更新也可能触发惰性初始化。这会在 CPU 断点预检与正式
    更新的不同顺序下改变无关的 CUDA RNG。这里只跳过全CPU参数组的设备
    检查，step/动量/衰减/精度全部仍调用官方实现；有加速器参数时保留检查。
    """

    def _accelerator_graph_capture_health_check(self):
        if all(parameter.device.type == 'cpu'
               for group in self.param_groups for parameter in group['params']):
            return
        return super()._accelerator_graph_capture_health_check()
