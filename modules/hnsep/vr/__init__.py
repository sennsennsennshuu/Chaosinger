# Copyright 2023 Team OpenVPI
# Licensed under the Apache License, Version 2.0; see LICENSE in this directory.
# 来源：OpenVPI DiffSinger 的 VR 谐噪分离实现；上游鸣谢 Vocal Remover 及 yxlllc 分支。
# 本项目迁入：保留网络参数名、运算和预训练权重格式，只补充本地接口与中文说明。
"""与交付 config.yaml / model.pt 对应的本地 VR 权重加载器。"""
from __future__ import annotations

from pathlib import Path


def load_sep_model(model_path, device='cpu'):
    """只读取纯 state_dict；维持原版网络规格并冻结全部参数。

    路径及配置的项目内约束由 preprocessing.vr_separator 先行核验。
    构造网络会随机初始化，使用独立 RNG 上下文避免改变训练／测试随机流。
    """
    import torch
    from .nets import CascadedNet
    from preprocessing.vr_separator import read_vr_config

    path = Path(model_path)
    config = read_vr_config(path.with_name('config.yaml'))
    with torch.random.fork_rng(devices=[]):
        model = CascadedNet(config['n_fft'], config['hop_length'],
            config['n_out'], config['n_out_lstm'], True, is_mono=config['is_mono'])
    weights = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.requires_grad_(False)
    return model.to(device).eval()


__all__ = ['load_sep_model']
