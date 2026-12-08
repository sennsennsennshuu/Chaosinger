"""只读上下文的 Reflow 监督适配层；积分实现与参数布局完全继承原模型。

mask 始终表示完整模型可见帧；loss_mask 只负责监督。前文输出直接梯度为零，
前文条件通过注意力影响目标句的间接梯度仍然存在，不能把两者混为泄漏。
"""
from __future__ import annotations

import torch

from modules.neural.model import ResidualFlow as _ResidualFlow


class ResidualFlow(_ResidualFlow):
    """保留原 state_dict、八步 endpoint/sample 与 ONNX 接口，仅分离训练计权。"""

    def training_loss(self, target, coarse, hidden, code, mask, *, loss_mask=None,
                      backbone_grad=1., return_components=False):
        """完整时轴做流匹配，只有目标句支持帧求误差；未知目标先净化再运算。"""
        visible = mask if loss_mask is None else loss_mask
        if (mask.dtype != torch.bool or visible.dtype != torch.bool
                or visible.shape != mask.shape or visible.device != mask.device):
            raise ValueError('Flow loss_mask 必须与完整 mask 同设备同形 bool[B,T]')
        visible = visible & mask
        if target.shape != coarse.shape or target.shape[:2] != mask.shape:
            raise ValueError('Flow 目标、粗 Mel 与完整时轴形状不同')
        if not torch.isfinite(target[visible]).all():
            raise ValueError('Flow 有效监督 Mel 不能含 NaN/Inf')
        # 只读帧不读取可能缺失的录音标签；其路径仍从部署可用的 coarse 出发。
        target = torch.where(visible[..., None], target.float(), coarse.detach().float())
        noise = torch.randn_like(target)
        start = torch.lerp(noise, coarse.detach().float(), self.t0)
        fraction = torch.rand((target.shape[0],), device=target.device)
        time = self.t0 + (1. - self.t0) * fraction
        path = torch.lerp(start, target, fraction[:, None, None])
        expected = (target - start) / (1. - self.t0)
        if backbone_grad != 1.:
            hidden = torch.lerp(hidden.detach(), hidden, backbone_grad)
            code = torch.lerp(code.detach(), code, backbone_grad)
        prediction = self.velocity(path.to(hidden.dtype), time, hidden, coarse.detach(), code, mask)
        # 必须在平方前清零未监督输出，NaN*0 无法屏蔽非法值与反向污染。
        difference = torch.where(visible[..., None], prediction.float() - expected, 0.)
        loss = difference.square().sum() / (visible.sum().clamp_min(1) * target.shape[-1])
        if return_components:
            return {'loss': loss, 'predicted_velocity': prediction,
                    'expected_velocity': expected, 'time': time}
        return loss
