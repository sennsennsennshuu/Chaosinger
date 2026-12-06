"""新正式模型的序列化合同：阻止同形旧权重借默认配置静默升级。"""
from __future__ import annotations

from collections.abc import Mapping
import torch

from basics.controls import registration_control


REGISTRATION_STATE_KEY = '_registration_contract_revision'


def validate_registration_weights(weights, *, prefix=''):
    """验证权重自己携带的持久化标记，不依据调用方新配置猜测来源版本。"""
    value = weights.get(prefix + REGISTRATION_STATE_KEY) if isinstance(weights, Mapping) else None
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.int64 or value.shape != torch.Size([])
            or value.layout != torch.strided or int(value.detach().cpu()) != 2):
        raise ValueError('权重缺少原生revision2序列化合同标记；拒绝同形旧weights或改标签迁移')


def _check_registration_load(module, state_dict, prefix, local_metadata, strict, missing, unexpected, errors):
    """即使调用方strict=False也拒绝旧载荷，避免微调忽略规则绕过能力边界。"""
    validate_registration_weights(state_dict, prefix=prefix)


def attach_registration_contract(module, revision):
    """标记不训练、不消耗随机数、不代替标签，只记录新程序的权重协议。"""
    registration_control(revision)
    module.register_buffer(REGISTRATION_STATE_KEY, torch.tensor(2, dtype=torch.int64), persistent=True)
    module.register_load_state_dict_pre_hook(_check_registration_load)
