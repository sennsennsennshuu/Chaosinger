"""训练整句身份状态扰动：独立计数随机流，不修改缓存或公开控制。

此模块只提供纯批次变换，不训练、不读写文件、不改全局随机状态。正式入口
仅为 TrainingRunner._consume；概率零逐对象返回原批次，旧配置精确兼容。
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import torch

from basics.controls import CATEGORIES, CONTINUOUS, STATE_DIM


DROPOUT_COUNT_KEY = '_identity_state_dropout_sentences'


def apply_identity_state_dropout(batch: dict[str, Any], *, probability: float,
                                 seed: int, rank: int, seen_microbatches: int) -> dict[str, Any]:
    """用独立 Bernoulli 掩码逐句替换17个非载波轴，保持同一批次所有目标一致。

    这是单臂条件扰动，不复制句子、不改变损失分母或主批曝光。每个微批使用
    seed/rank/已消费微批数确定的CPU Generator；已消费计数本来就进入正式
    checkpoint，恢复不需要增加随机状态槽。调用不会消费主CPU/CUDA随机流。

    只复制condition_state；缓存、F0、UV、时长、mask等对象逐一共享原引用。
    10/11载波维在有效帧逐值保留；padding统一为0。中立类别使用合法概率，
    不能把19维全清零。验证/推理没有调用方，因此公开控制仍走原有接线。
    """
    if type(probability) not in (int, float) or not math.isfinite(probability) or not 0. <= probability <= 1.:
        raise ValueError('acoustic_identity_state_dropout必须为[0,1]的有限数值')
    # 此分支必须早于张量检查、独立Generator构造或任何字典复制。
    if probability == 0.:
        return batch
    for name, value in (('seed', seed), ('rank', rank), ('seen_microbatches', seen_microbatches)):
        if type(value) is not int or value < 0 or (name == 'seed' and value >= 2**63):
            raise ValueError(f'身份状态扰动{name}必须为合法非负整数')
    state, mask = batch.get('condition_state'), batch.get('frame_mask')
    if (not isinstance(state, torch.Tensor) or state.ndim != 3
            or state.shape[-1] != STATE_DIM or STATE_DIM != 19 or min(state.shape[:2]) < 1
            or not state.is_floating_point() or not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool or tuple(mask.shape) != tuple(state.shape[:2])
            or mask.device != state.device):
        raise ValueError('身份状态扰动要求浮点[B,T,19] state和同设备bool[B,T] frame_mask')
    # 固定域名隔离其它采样功能；ASCII规范编码避免Python hash随机盐或平台字节序。
    counter = f'chaosinger.identity_state_dropout.v1:{seed}:{rank}:{seen_microbatches}'.encode('ascii')
    counter_seed = int.from_bytes(hashlib.sha256(counter).digest()[:8], 'little') & (2**63 - 1)
    generator = torch.Generator(device='cpu').manual_seed(counter_seed)
    selected = torch.rand(state.shape[0], generator=generator, device='cpu') < probability
    # 实际句数在CPU随机掩码上直接收割，不触发GPU同步。仅p>0提供计数键。
    selected_count = int(selected.sum())
    if selected_count == 0:
        return {**batch, DROPOUT_COUNT_KEY: 0}
    selected = selected.to(device=state.device)[:, None, None]
    neutral = state.new_tensor(
        [2. * (item.neutral - item.lower) / (item.upper - item.lower) - 1. for item in CONTINUOUS]
        + [1. / len(items) for items in CATEGORIES.values() for _ in items])
    changed = state.clone()
    # 不用整块where后再重写载波，直接保证载波有效帧的原始值和梯度路径不变。
    changed[..., :10] = torch.where(selected, neutral[:10], state[..., :10])
    changed[..., 12:] = torch.where(selected, neutral[12:], state[..., 12:])
    changed = changed.masked_fill(~mask[..., None], 0.)
    return {**batch, 'condition_state': changed, DROPOUT_COUNT_KEY: selected_count}
