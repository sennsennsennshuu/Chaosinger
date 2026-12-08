"""项目自定义优化器；联合 Muon、Gram Newton–Schulz 与 AdamW 参数分组。"""

from .chained_optimizer import ChainedOptimizer, OptimizerSpec
from .muon import AdamWConv1d, AdamWLinear, Muon, Muon_AdamW, get_params_for_muon, mark_adamw

__all__ = [
    'AdamWConv1d', 'AdamWLinear', 'ChainedOptimizer', 'Muon', 'Muon_AdamW',
    'OptimizerSpec', 'get_params_for_muon', 'mark_adamw',
]
