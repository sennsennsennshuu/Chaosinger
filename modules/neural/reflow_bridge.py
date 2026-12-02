"""与部署初态一致的浅层Flow训练路径；不读取推理阶段不可得的录音。"""
from __future__ import annotations

import torch


def deployment_training_bridge(target, coarse, noise, time, t0):
    """返回训练位置及对原时间t的速度目标。

    推理从z=(1-t0)*noise+t0*coarse开始，训练也必须覆盖这类带粗谱误差
    的位置。用u=(t-t0)/(1-t0)将[z,target]映射回同一个[t0,1]时间轴。
    速度是对t而不是u求导，因此必须除以(1-t0)。粗谱只提供起点和条件，
    在此处断梯度，避免主Mel头通过移动起点来降低辅助速度误差。
    真实细腻气声、清辅音和静段全部沿用原target，不阈值化或截断目标。
    """
    start = torch.lerp(noise, coarse.float().detach(), t0)
    fraction = (time - t0) / (1. - t0)
    position = torch.lerp(start, target.float(), fraction[:, None, None])
    velocity = (target.float() - start) / (1. - t0)
    return position, velocity
