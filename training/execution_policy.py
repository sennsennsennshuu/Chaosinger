"""训练CLI的可恢复GPU执行策略；不属于数据/教师/模型配置指纹。

默认不改变任何后端。已通过独立配对的正式启动可登记确定性后端，
后续原scripts.train续训自动复用，避免恢复后悄悄回到非确定性反向。
"""
from __future__ import annotations

import json
import os
from pathlib import Path


SCHEMA = 'chaosinger.training_execution.v1'


def configure(config, *, resume, explicit=None):
    """只读取已登记策略；创建/批准由独立验收启动入口完成。

    这里不创建CUDA上下文、不初始化权重、不改主RNG，CUBLAS工作区必须
    在第一次CUDA线性运算前设置。未知字段/错误类型拒绝，不猜测旧版本。
    从零新训不继承旧运行侧文件，只有明确的续训才复用。
    """
    from basics.config import PROJECT_ROOT, project_path
    path = project_path(Path(config.training.output_dir) / 'training_execution.json', output=True)
    policy = None
    if resume is not None and path.exists():
        policy = json.loads(path.read_text(encoding='utf-8'))
        allowed = {'schema', 'strict_deterministic', 'cublas_workspace_config', 'allocator', 'admission_sha256'}
        if (not isinstance(policy, dict) or set(policy) != allowed or policy['schema'] != SCHEMA
                or type(policy['strict_deterministic']) is not bool
                or policy['cublas_workspace_config'] != ':4096:8'
                or policy['allocator'] != 'expandable_segments:True'
                or not isinstance(policy['admission_sha256'], str)
                or len(policy['admission_sha256']) != 64
                or any(ch not in '0123456789abcdef' for ch in policy['admission_sha256'])):
            raise ValueError('训练执行策略损坏或含未知字段')
    if explicit is not None and type(explicit) is not bool:
        raise ValueError('确定性执行开关必须为布尔值或None')
    enabled = explicit if explicit is not None else (policy['strict_deterministic'] if policy else None)
    if enabled is None:
        return {'status': 'library_defaults_preserved', 'registered_policy': False}
    import torch
    if enabled:
        previous = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
        if torch.cuda.is_initialized() and previous != ':4096:8':
            raise RuntimeError('CUDA上下文已创建且cuBLAS工作区不匹配，拒绝晚切确定性执行')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if policy is not None:
        previous_allocator = os.environ.get('PYTORCH_CUDA_ALLOC_CONF')
        if torch.cuda.is_initialized() and previous_allocator != policy['allocator']:
            raise RuntimeError('CUDA上下文已创建且分配器不匹配，拒绝晚切执行策略')
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = policy['allocator']
    torch.use_deterministic_algorithms(enabled)
    torch.backends.cudnn.deterministic = enabled
    if enabled:
        torch.backends.cudnn.benchmark = False
    return {'status': 'strict_deterministic_enabled' if enabled else 'strict_deterministic_disabled',
            'registered_policy': policy is not None, 'explicit': explicit,
            'path': path.relative_to(PROJECT_ROOT).as_posix()}
