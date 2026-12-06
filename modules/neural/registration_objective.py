"""独立声区的Bernoulli分布一致性；目标来自同合同教师，不生成生理标签。"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def bernoulli_kl_logits(posterior, prior):
    """逐轴KL(q||p)，包含事件与补事件；不用softmax造成隐式配额。"""
    q, p = posterior.float(), prior.float()
    probability = q.sigmoid()
    return (probability * (F.logsigmoid(q) - F.logsigmoid(p))
            + (1. - probability) * (F.logsigmoid(-q) - F.logsigmoid(-p)))


def bernoulli_anchor_loss(logits, target, mask):
    """软教师目标的逐轴KL；端点0/1精确合法，缺失项不贡献梯度。

    BCE减去固定教师熵，使一致时为零。这里约束工作坐标，不证明生理解耦。
    mask必须与四轴同形，不能把整帧标签广播成四份独立物理证据。
    """
    if logits.shape != target.shape or mask.shape != target.shape or target.shape[-1] != 4:
        raise ValueError('独立声区教师及逐轴mask必须与logits同形[B,T,4]')
    target = target.detach().float()
    known = mask.bool()
    if (not torch.isfinite(target).all() or ((target < 0) | (target > 1)).any()
            or not torch.isfinite(mask).all() or ((mask != 0) & (mask != 1)).any()):
        raise ValueError('独立声区教师必须有限、位于[0,1]且使用0/1逐轴mask')
    entropy = -(torch.xlogy(target, target) + torch.xlogy(1. - target, 1. - target))
    loss = F.binary_cross_entropy_with_logits(logits.float(), target, reduction='none') - entropy
    return torch.where(known, loss, 0.).sum() / known.sum().clamp_min(1)
