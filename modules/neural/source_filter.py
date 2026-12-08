"""v3声门激励：与冻结PC-NSF共用相位，残差有界，噪声受声门周期调制。

q/相位是渲染变量，不能冒认测得的生理开商。真实接触商和高频能量由有效标注
独立监督；本模块不保留旧波形、旧状态或旧声区的兼容入口。
"""
from __future__ import annotations
import math
import torch
from torch import nn

SOURCE_DIM = 12

class SourceFilter(nn.Module):
    def __init__(self, sample_rate=44100, hop=512, *, revision=3, residual_budget=.25):
        super().__init__()
        if revision != 3 or not 0 < residual_budget <= .25:
            raise ValueError('v3仅接受声门revision3及(0,0.25]残差预算')
        self.sample_rate, self.hop, self.revision = sample_rate, hop, revision
        self.residual_budget = float(residual_budget)
        self.register_buffer('harmonics', torch.arange(1, 17, dtype=torch.float32), persistent=False)

    def _coefficients(self, parameters, f0):
        """解析脉冲的谐波系数；无逐样本递归，保留参数的完整梯度。"""
        # CQ监督首参数的sigmoid；这里只用反向有界映射控制脉冲宽度，非生理开商标定。
        q = .8 - .6 * parameters[..., :1].sigmoid()
        k = self.harmonics.to(parameters)
        x = q * k
        # 用标准算子表达sinc，避免导出依赖ORT未实现的专用算子。
        # where两侧都用安全分母，禁止被丢弃分支的0/0污染反向。
        def sinc(value):
            angle=math.pi*value
            near=angle.abs()<1e-3
            safe=torch.where(near,torch.ones_like(angle),angle)
            return torch.where(near,1-angle.square()/6+angle.pow(4)/120,angle.sin()/safe)
        profile = .5*q*(sinc(x)+.5*(sinc(x-1)+sinc(x+1)))
        tilt = torch.exp(-(.1+.9*parameters[..., 1:2].sigmoid())*k/8)
        shift = .2*parameters[..., 2:3].tanh()
        centers = torch.tensor([700., 1800., 3000.], device=parameters.device)
        centers = centers*(1+.2*parameters[..., 3:6].tanh())
        frequency = f0[..., None]*k
        width = 150+450*parameters[..., 6:7].sigmoid()
        formants = torch.exp(-.5*((frequency[..., None]-centers[..., None, :])/width[..., None]).square()).mean(-1)
        amplitude = (.5+parameters[..., 7:8].sigmoid())*profile*tilt*(.3+.7*formants)
        angle = 2*math.pi*k*shift
        return amplitude*angle.cos(), amplitude*angle.sin()

    def render_residual(self, parameters, f0, voiced, mask, phase, *, source_hop, source_sample_rate):
        """零头产生严格零残差；按内部Nyquist限带，系数L1限制样本预算。"""
        p = parameters.float()
        real, imag = self._coefficients(p, f0)
        neutral_r, neutral_i = self._coefficients(torch.zeros_like(p), f0)
        real, imag = real-neutral_r, imag-neutral_i
        active = voiced & mask
        following = torch.cat((f0[:, 1:], f0[:, -1:]), 1)
        freq = torch.maximum(f0, following)[..., None]*self.harmonics.to(p)
        nyquist = source_sample_rate/2
        taper = ((.95*nyquist-freq)/(.1*nyquist)).clamp(0, 1)*active[..., None]
        real, imag = real*taper, imag*taper
        norm = (real.abs()+imag.abs()).sum(-1, keepdim=True)
        scale = self.residual_budget/norm.clamp_min(self.residual_budget)
        real, imag = real*scale, imag*scale
        alpha = torch.arange(source_hop, device=p.device, dtype=p.dtype)/source_hop
        def interpolate(value):
            tail = torch.cat((value[:, 1:], value[:, -1:]), 1)
            return torch.lerp(value[..., None], tail[..., None], alpha)*(taper>0)[..., None]
        angles = 2*math.pi*phase.reshape(*f0.shape, source_hop)[:, :, None, :]*self.harmonics.to(phase)[None, None, :, None]
        residual = (angles.cos()*interpolate(real)-angles.sin()*interpolate(imag)).sum(2)
        return (residual*active[..., None]).flatten(1).float()

    def noise_gate(self, parameters, phase, voiced, mask, *, source_hop):
        """清音alpha严格为0。周期取余后限制开口窗，避免q产生非整数子周期。"""
        p = parameters.float()
        alpha = p[..., 8].sigmoid()*(voiced & mask).float()
        q, offset = .2+.6*p[..., 9].sigmoid(), .5*p[..., 10].tanh()
        def samples(value):
            return value.repeat_interleave(source_hop, 1)[:, None, :]
        local = torch.remainder(phase-samples(offset).to(phase), 1.)
        opening = samples(q).to(phase)
        pulse = torch.sin(math.pi*local/opening).square()*(local<opening)
        return ((1-samples(alpha))+samples(alpha)*pulse).float()

    def excitation(self, parameters, f0, voiced, mask, phase, noise, *, source_hop, source_sample_rate):
        if parameters.shape[-1] != SOURCE_DIM:
            raise ValueError('v3微观激励参数必须为12维，拒绝旧8维条件')
        residual = self.render_residual(parameters, f0, voiced, mask, phase,
            source_hop=source_hop, source_sample_rate=source_sample_rate)
        gate = self.noise_gate(parameters, phase, voiced, mask, source_hop=source_hop)
        # RNG在调用方，训练、导出和ORT使用完全相同的显式噪声。
        gain = .003*torch.exp(2*parameters[..., 11].tanh()).repeat_interleave(source_hop, 1)[:, None, :]
        visible = mask.repeat_interleave(source_hop, 1)[:, None, :]
        carrier = torch.sin(2*math.pi*phase).float()
        return (carrier+residual[:, None, :]+noise*gain*gate)*visible

