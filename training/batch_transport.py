"""训练批的内部主机封装：只遍历张量，不复制已经由 JSON 构建的清单树。"""
from __future__ import annotations

from collections.abc import Mapping
from numbers import Number
from typing import Any

import torch


# 这些字段由生产数据读取器从 JSON 构建，不包含张量。只在顶层按字段契约跳过；
# 新增的未知字段仍递归处理，不能因优化吞掉未来的嵌套监督张量。
CPU_METADATA_KEYS = frozenset({
    'uid', 'dataset', 'singer', 'language', 'audio', 'group', 'feature',
    'metadata', 'manifest_record',
})
CPU_LENGTH_KEYS = frozenset({'frame_lengths', 'token_lengths', 'lengths', 'num_frames'})


def _cpu_frame_count(data: dict[str, Any]) -> None:
    """在 CPU collate 后只算一次有效帧数，后续 pin/搬运均沿用这个整数。"""
    mask = data.get('frame_mask')
    if ('_cpu_frame_count' not in data and isinstance(mask, torch.Tensor)
            and mask.device.type == 'cpu'):
        data['_cpu_frame_count'] = int(mask.sum())


def _recursive(value: Any, tensor_action, memo: dict[int, Any], *, transfer=False) -> Any:
    """未知字段沿原 dict/list/tuple 规则递归，同时保持重复张量的对象别名。"""
    if isinstance(value, torch.Tensor):
        key = id(value)
        if key not in memo:
            memo[key] = tensor_action(value)
        return memo[key]
    if value is None or isinstance(value, (str, bytes, Number)):
        return value
    key = id(value)
    if key in memo:
        return memo[key]
    if isinstance(value, Mapping):
        result = {}
        memo[key] = result
        result.update({k: (v if transfer and k in CPU_LENGTH_KEYS else
                           _recursive(v, tensor_action, memo, transfer=transfer))
                       for k, v in value.items()})
        if transfer and '_cpu_frame_count' not in result:
            mask = value.get('frame_mask')
            if isinstance(mask, torch.Tensor) and mask.device.type == 'cpu':
                result['_cpu_frame_count'] = int(mask.sum())
        return result
    if isinstance(value, list):
        result = []
        memo[key] = result
        result.extend(_recursive(v, tensor_action, memo, transfer=transfer) for v in value)
        return result
    if isinstance(value, tuple):
        result = tuple(_recursive(v, tensor_action, memo, transfer=transfer) for v in value)
        memo[key] = result
        return result
    # 不对未知自定义对象假设“里面没有 Tensor”，避免静默留在错误设备。
    raise TypeError(f'未知批字段类型 {type(value).__name__}，请显式登记其张量搬运规则')


def _transport(data: dict[str, Any], tensor_action, *, transfer=False) -> dict[str, Any]:
    """一次浅遍历处理生产顶层字段；只有未知容器进入递归兼容路径。"""
    memo: dict[int, Any] = {}
    result = {}
    for key, value in data.items():
        if key in CPU_LENGTH_KEYS:
            result[key] = value
        elif isinstance(value, torch.Tensor):
            result[key] = _recursive(value, tensor_action, memo, transfer=transfer)
        elif key in CPU_METADATA_KEYS:
            result[key] = value
        else:
            result[key] = _recursive(value, tensor_action, memo, transfer=transfer)
    return result


class HostBatch:
    """仅供训练 DataLoader 使用，不继承 Mapping/dict/list/Sequence。

    这样不同 Torch 版本都会调用自定义 pin_memory，不会先递归几十万清单节点。
    data 持有 collator 返回的原字典；常用只读方法兼容已有 CPU 批调用。
    """

    def __init__(self, data: dict[str, Any]):
        if not isinstance(data, dict):
            raise TypeError('HostBatch.data 必须是 collator 返回的普通字典')
        self.data = data
        _cpu_frame_count(data)

    def __getitem__(self, key):
        return self.data[key]

    def get(self, key, default=None):
        return self.data.get(key, default)

    def keys(self):
        return self.data.keys()

    def items(self):
        return self.data.items()

    def __len__(self):
        return len(self.data)

    def pin_memory(self):
        """长度留 CPU；重复张量只 pin 一次，所有 JSON 元数据保留原引用。"""
        return HostBatch(_transport(self.data, lambda tensor: tensor.pin_memory()))


class CollateTransport:
    """顶层可 pickle 的 callable，兼容 Windows/Linux spawn worker。"""

    def __init__(self, base_collator):
        self.base_collator = base_collator

    def __call__(self, items):
        return HostBatch(self.base_collator(items))


def transfer_batch(batch: HostBatch | dict[str, Any], device) -> dict[str, Any]:
    """返回普通训练字典；不导入 runner，避免接线时形成循环依赖。"""
    data = batch.data if isinstance(batch, HostBatch) else batch
    if not isinstance(data, dict):
        raise TypeError('transfer_batch 仅接受 HostBatch 或普通批字典')
    device = torch.device(device)
    # 普通 dict 调用也具有原 _to_device 的 CPU 帧数语义，但不修改调用方字典。
    result = _transport(data, lambda tensor: tensor.to(device, non_blocking=device.type == 'cuda'),
                        transfer=True)
    if '_cpu_frame_count' not in result:
        mask = data.get('frame_mask')
        if isinstance(mask, torch.Tensor) and mask.device.type == 'cpu':
            result['_cpu_frame_count'] = int(mask.sum())
    return result
