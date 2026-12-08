"""G节预处理配置：只校验相对路径与有限阈值，不加载网络或修改数据。"""
from __future__ import annotations
from collections.abc import Mapping
import math
from basics.config import project_path

DEFAULTS = {'vr_checkpoint': 'checkpoints/vr/model.pt', 'vr_device': 'auto',
    'minimum_rms_dbfs': -65., 'min_observation_quality': .2, 'neighbor_max_gap_seconds': 3.,
    'channel_policy': 'reject'}

def preprocessing_options(*layers):
    """按全局analysis→全局preprocessing→条目覆盖顺序合并，拒绝未知项和布尔数值。"""
    result = dict(DEFAULTS)
    for layer in layers:
        if not isinstance(layer, Mapping) or set(layer)-set(DEFAULTS):
            raise ValueError('preprocessing/analysis含未知参数：' + str(layer))
        result.update(layer)
    project_path(result['vr_checkpoint'])
    if result['vr_device'] not in ('cpu','cuda','auto'):
        raise ValueError('vr_device必须为cpu/cuda/auto')
    if result['channel_policy'] not in ('reject', 'mean'):
        raise ValueError('channel_policy必须为reject或mean')
    for key in ('minimum_rms_dbfs','min_observation_quality','neighbor_max_gap_seconds'):
        value=result[key]
        if type(value) not in (int,float) or not math.isfinite(value):
            raise ValueError(key+'必须为有限数')
    if not -120 <= result['minimum_rms_dbfs'] <= 0:
        raise ValueError('minimum_rms_dbfs超出[-120,0]')
    if not 0 <= result['min_observation_quality'] <= 1 or not 0 <= result['neighbor_max_gap_seconds'] <= 60:
        raise ValueError('观测质量/前句间隔越界')
    return result
