"""身份训练的整句语言条件增强：只扰动冗余语言向量，保留原监督。

音素 token 已携带 zh/ja/en 等语言前缀时，本变换可用于削弱整句语言
条件与歌手身份的绑定。它不增加真实跨语种录音、音素标签或质量证据。
模块仅提供纯批次变换，不读写数据、不训练、不触碰全局随机状态。
"""
from __future__ import annotations

from collections.abc import Sequence
import hashlib
import math
from typing import Any

import torch


AUGMENTED_COUNT_KEY = '_identity_language_augmented_sentences'
_INT64_MAX = 2**63 - 1


def apply_identity_language_augmentation(
    batch: dict[str, Any],
    *,
    probability: float,
    languages: Sequence[int],
    seed: int,
    rank: int,
    seen_microbatches: int,
) -> dict[str, Any]:
    """按句独立采样，并从固定语言表中均匀选择不同于原值的语言 ID。

    probability 必须是 [0, 1] 内的有限 Python int/float，bool 不合法。
    概率为零时，仅检查概率，随即逐对象返回 batch；不读取批次内容或
    其它参数，不创建 Generator，不新增计数键，保持旧配置的惰性路径。

    启用时，languages 必须是至少含两个不同非负 Python int 的有序序列，
    每个 ID 都能由 int64 表示；保持调用方顺序，不排序、不静默去重。
    seed 为 [0, 2**63) 内的 Python int；rank 和 seen_microbatches 为
    非负 Python int，均拒绝 bool、浮点数和字符串。language_id 要求为
    CPU/CUDA 上非空、稠密的 int64[B] 张量，且每个原值都在 languages 内。

    SHA-256 的固定 ASCII 域与 seed/rank/已消费微批计数共同确定独立
    CPU Generator，因此同一计数可重放，且不消费主 CPU/CUDA 随机流。
    每句先做 Bernoulli 抽样，采中后在其余语言中等概率选择；整句只用
    一个语言 ID。调用方应从 checkpoint 恢复 seen_microbatches，并在
    整个实验中保持 languages 的顺序固定。

    p>0 总是返回新字典及 Python int 计数，即使没有采中也明确计零。
    仅有实际替换时才复制 language_id，输出保持原张量的设备和 dtype；
    其它所有值逐一共享原引用，包括身份、音素、状态、F0/UV、GT mel、
    mask、样本权重和标注元信息。原批次、样本数与损失分母均不修改。
    """
    # 先检查范围再调用 isfinite，避免超大 Python int 在转浮点时溢出。
    if (type(probability) not in (int, float)
            or not 0.0 <= probability <= 1.0
            or not math.isfinite(probability)):
        raise ValueError('identity_language_augmentation probability 必须为 [0,1] 的有限数值')
    if probability == 0.0:
        return batch

    for name, value in (('seed', seed), ('rank', rank), ('seen_microbatches', seen_microbatches)):
        if type(value) is not int or value < 0 or (name == 'seed' and value > _INT64_MAX):
            bound = '[0, 2**63) 内的' if name == 'seed' else '非负'
            raise ValueError(f'身份语言增强 {name} 必须为{bound} Python int，不能使用 bool')

    # 拒绝无序容器、生成器和二进制/文本序列；快照不改变调用方原有顺序。
    if (not isinstance(languages, Sequence)
            or isinstance(languages, (str, bytes, bytearray, memoryview))):
        raise ValueError('身份语言增强 languages 必须为至少两个不同非负 int 的有序序列')
    language_values = tuple(languages)
    if (len(language_values) < 2
            or any(type(value) is not int or not 0 <= value <= _INT64_MAX
                   for value in language_values)):
        raise ValueError('身份语言增强 languages 必须含至少两个非负 Python int，且均在 int64 范围内')
    if len(set(language_values)) != len(language_values):
        raise ValueError('身份语言增强 languages 不能包含重复 ID，调用方必须固定去重后的顺序')

    if not isinstance(batch, dict):
        raise ValueError('身份语言增强 batch 必须为字典')
    language_id = batch.get('language_id')
    if (not isinstance(language_id, torch.Tensor) or language_id.dtype != torch.int64
            or language_id.ndim != 1 or language_id.numel() < 1
            or language_id.layout != torch.strided):
        raise ValueError('身份语言增强 language_id 必须为非空稠密 torch.int64[B] 张量')
    if language_id.device.type not in ('cpu', 'cuda'):
        raise ValueError('身份语言增强 language_id 必须位于 CPU 或 CUDA 设备')

    # 只把语言向量收集到 CPU；不读取、复制或改写任何其它批次字段。
    original_values = language_id.detach().to(device='cpu').tolist()
    language_positions = {value: index for index, value in enumerate(language_values)}
    invalid = sorted({value for value in original_values if value not in language_positions})
    if invalid:
        raise ValueError(f'身份语言增强 language_id 含有不在 languages 中的值：{invalid}')

    # 稳定哈希隔离其它增强的随机域；不用受 Python 进程随机盐影响的 hash()。
    counter = f'chaosinger.identity_language_augmentation.v1:{seed}:{rank}:{seen_microbatches}'.encode('ascii')
    counter_seed = int.from_bytes(hashlib.sha256(counter).digest()[:8], 'little') & _INT64_MAX
    generator = torch.Generator(device='cpu').manual_seed(counter_seed)
    # 显式指定设备和精度，避免全局默认 dtype/device 改变抽样结果。
    selected = torch.rand(len(original_values), generator=generator,
                          device='cpu', dtype=torch.float64) < probability
    selected_count = int(selected.sum().item())
    if selected_count == 0:
        return {**batch, AUGMENTED_COUNT_KEY: 0}

    selected_rows = selected.nonzero(as_tuple=False).flatten()
    original_positions = torch.tensor([language_positions[value] for value in original_values],
                                      dtype=torch.int64, device='cpu')
    # 在 K-1 个位置中均匀抽样，再跨过原语言所在位置；无拒绝采样或重试。
    choices = torch.randint(len(language_values) - 1, (selected_count,), generator=generator,
                            dtype=torch.int64, device='cpu')
    choices = choices + (choices >= original_positions[selected_rows]).to(dtype=torch.int64)
    language_table = torch.tensor(language_values, dtype=torch.int64, device='cpu')
    replacements = language_table[choices]

    changed = language_id.clone()
    changed[selected_rows.to(device=language_id.device)] = replacements.to(device=language_id.device)
    return {**batch, 'language_id': changed, AUGMENTED_COUNT_KEY: selected_count}
