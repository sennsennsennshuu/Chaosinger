"""旧VAR颤音通道的显式重定心；不会在普通加载或导出时自动执行。

饱和父的两个输出行需要独立迁移。保留其它参数、EMA及优化器状态，明确
清空被重置行的动量，避免旧方向下一步再次把它们推回tanh死区。初始化
的5.5Hz/5cents只是小幅可学习起点，不是任何录音的颤音真值或训练标签。
"""
from __future__ import annotations

import math

import torch


@torch.no_grad()
def recenter_vibrato_axes(model, optimizer, ema, *, rate_hz=5.5, extent_cents=5.):
    """重置prior.mean第10/11行，并返回可审计的精确迁移范围。

    调用方必须已严格恢复旧父的全部状态；本函数只产生显式新版本起点，
    不伪装成旧目标的逐位严格续训。旧父及其保存文件不被修改。
    """
    if (model.config.task != 'variance' or model.config.model.variance_vibrato_revision != 1
            or not math.isfinite(rate_hz) or not 0. < rate_hz < 12.
            or not math.isfinite(extent_cents) or not 0. < extent_cents < 200.):
        raise ValueError('重定心只支持显式v1 VAR和合法有限非端点物理值')
    head = model.prior.mean
    if head.out_features != 12 or head.bias is None:
        raise ValueError('原状态头形状不匹配，拒绝按错误行迁移')
    indices = torch.tensor([10, 11], device=head.weight.device)
    encoded = head.bias.new_tensor([rate_hz / 6. - 1., extent_cents / 100. - 1.])
    raw = torch.atanh(encoded)
    # DS联合优化器的真实动量位于子优化器，不能只读顶层空state。
    branches = list(getattr(optimizer, 'optimizers', [optimizer]))
    rows = {}
    for name, parameter in [('prior.mean.weight', head.weight), ('prior.mean.bias', head.bias)]:
        old = parameter.detach().index_select(0, indices).cpu().clone()
        if parameter.ndim == 2:
            parameter.index_fill_(0, indices, 0.)
        else:
            parameter.index_copy_(0, indices, raw.to(parameter))
        cleared = []
        for branch_index, branch in enumerate(branches):
            for state_name, value in branch.state.get(parameter, {}).items():
                if isinstance(value, torch.Tensor) and value.shape == parameter.shape:
                    value.index_fill_(0, indices.to(value.device), 0.)
                    cleared.append(f'{branch_index}:{state_name}')
        if ema.shadow is not None:
            target = ema.shadow[name]
            target.index_copy_(0, indices.to(target.device), parameter.index_select(0, indices).to(target))
        rows[name] = {'rows': [10, 11], 'old_l2': float(old.float().norm()),
                      'new_l2': float(parameter.index_select(0, indices).float().norm()),
                      'optimizer_buffers_cleared': cleared}
    return {'schema': 'chaosinger.variance_vibrato_recenter.v1', 'rows': rows,
            'initial_rate_hz': rate_hz, 'initial_extent_cents': extent_cents,
            'other_weights_unchanged': True, 'initialization_is_ground_truth': False}
