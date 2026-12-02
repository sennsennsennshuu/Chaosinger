"""共享中立歌手条件的整句采样；仅变换内存批次，不执行训练或写入权重。

中立表示不指定歌手的共享先验，不承诺尚未训练的零向量具备歌唱能力。
正式调用、成功消费微批的曝光归约及断点计数恢复由训练runner负责。
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import torch


BASE_RECORDS_KEY = '_speaker_base_records'
INTERPOLATION_RECORDS_KEY = '_speaker_interpolation_records'


def prepare_speaker_strength(
    batch: dict[str, Any],
    *,
    base_probability: float,
    interpolation_probability: float,
    seed: int,
    rank: int,
    seen_microbatches: int,
) -> dict[str, Any]:
    """按句互斥采样0%、严格中间强度和100%，保留所有原监督引用。

    两项概率必须是[0,1]内的有限Python int/float，拒绝bool且总和不得
    超过1。均为0时只校验概率，随即返回原batch对象；不检查批次或计数，
    不创建Generator、不附加字段，也不推进主Python/Torch随机流。

    启用时seed要求[0,2**63)内Python int；rank和seen_microbatches为
    非负Python int，拒绝bool、浮点及字符串。固定ASCII域的SHA-256将
    三个计数映射到局部CPU Generator，同一计数及批次顺序可严格重放。
    seen_microbatches必须取实际已消费微批数，不得用优化器步数代替。

    返回浅拷贝字典，speaker_strength为speaker_id设备上的float32[B]。
    两个计数始终是CPU侧Python int，包括采中0句的情况；计数描述本次
    条件曝光候选。成功消费微批后，runner沿用原collect在optimizer前
    归约曝光；失败只进入诊断，正式提交仍受safe_to_save保护。
    """
    for name, probability in (('base_probability', base_probability),
                              ('interpolation_probability', interpolation_probability)):
        # 先做范围比较，再做isfinite，超大Python整数也只报清晰的ValueError。
        if (type(probability) not in (int, float)
                or not 0. <= probability <= 1. or not math.isfinite(probability)):
            raise ValueError(f'{name} 必须为[0,1]内的有限数值，不能使用bool')
    if base_probability + interpolation_probability > 1.:
        raise ValueError('base_probability 与 interpolation_probability 之和不能超过1')
    if base_probability == 0. and interpolation_probability == 0.:
        return batch

    for name, value in (('seed', seed), ('rank', rank), ('seen_microbatches', seen_microbatches)):
        if type(value) is not int or value < 0 or (name == 'seed' and value >= 2**63):
            raise ValueError(f'{name} 必须为合法非负Python int，seed须小于2**63；不能使用bool')
    if not isinstance(batch, dict):
        raise ValueError('共享先验采样的batch必须为字典')
    speaker_id = batch.get('speaker_id')
    if (not isinstance(speaker_id, torch.Tensor) or speaker_id.dtype != torch.int64
            or speaker_id.ndim != 1 or speaker_id.numel() < 1
            or speaker_id.layout != torch.strided
            or speaker_id.device.type not in ('cpu', 'cuda')):
        raise ValueError('共享先验采样要求CPU/CUDA上的非空稠密torch.int64[B] speaker_id')

    counter = f'chaosinger.speaker_base.v1:{seed}:{rank}:{seen_microbatches}'.encode('ascii')
    local_seed = int.from_bytes(hashlib.sha256(counter).digest()[:8], 'little') & (2**63 - 1)
    generator = torch.Generator(device='cpu').manual_seed(local_seed)
    # 用一个分类随机数产生互斥路由，不串联两个Bernoulli导致概率偏差。
    selection = torch.rand(speaker_id.shape[0], generator=generator, device='cpu', dtype=torch.float64)
    base = selection < base_probability
    interpolation = ((selection >= base_probability)
                     & (selection < base_probability + interpolation_probability))
    base_records, interpolation_records = int(base.sum()), int(interpolation.sum())
    strength = torch.ones(speaker_id.shape[0], dtype=torch.float32, device='cpu')
    strength[base] = 0.
    if interpolation_records:
        # float32可精确表示的开区间网格，排除rand可能产生的0，也不通过
        # clamp把端点概率堆到0或1。所有中间句均满足严格的0<a<1。
        levels = 2**24
        sampled = torch.randint(1, levels, (interpolation_records,), generator=generator, device='cpu')
        strength[interpolation] = sampled.to(torch.float32) / levels
    return {**batch, 'speaker_strength': strength.to(device=speaker_id.device),
            BASE_RECORDS_KEY: base_records, INTERPOLATION_RECORDS_KEY: interpolation_records}
