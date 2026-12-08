"""v3训练、推理和导出唯一的冻结PC-NSF接线，禁止source_only分支。"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
from modules.nsf_hifigan.models import load_model

class FrozenVocoder(nn.Module):
    """冻结权重不等于no_grad：Mel与激励上的VJP必须保留。"""
    def __init__(self, checkpoint, *, audio_spec=None):
        super().__init__()
        self.generator, self.specification = load_model(checkpoint, audio_spec=audio_spec)
        self.generator.requires_grad_(False).eval()
        if not self.generator.mini_nsf:
            raise ValueError('v3只使用校验通过的PC-NSF mini_nsf')
        self.has_noise = True

    def train(self, mode=True):
        super().train(False)
        return self

    def forward_with_source(self, mel, f0, source, *unused):
        g = self.generator
        x = g.conv_pre(mel.transpose(1, 2))
        # source已经含受周期门控制的激励，不再在帧域添加未锁相噪声。
        for index in range(g.num_upsamples):
            x = g.ups[index](F.leaky_relu(x, .1))
            if index == 1:
                x = x+g.source_conv(source.to(x.dtype))
            start = index*g.num_kernels
            accumulated = g.resblocks[start](x)
            for offset in range(1, g.num_kernels):
                accumulated = accumulated+g.resblocks[start+offset](x)
            x = accumulated/g.num_kernels
        return torch.tanh(g.conv_post(F.leaky_relu(x, .01)))[:, 0, :]

    def forward(self, mel, f0):
        return self.forward_with_source(mel, f0, self.generator.fastsinegen(f0))

def render_acoustic_waveform(vocoder, source_filter, parameters, mel, f0, voiced, mask, vocoder_noise,
                             *, phase=None):
    """只积分实际声码器相位一次，VJP同时通向Mel和12维微观头。

    整句推理/ONNX默认仍由真实生成器积分，接口和数学路径保持一致。训练短窗可
    显式传入同一整句相位的切片，避免每个上下文窗从零重新积分导致载波错位；
    这是未新增学习参数的训练接线，不能替换成估算相位偏移或detach截断梯度。
    """
    if source_filter.revision != 3:
        raise ValueError('v3波形渲染拒绝旧声门合同')
    generator = vocoder.generator
    if phase is None:
        phase = generator.source_phase(f0)
    elif (not isinstance(phase, torch.Tensor) or phase.dtype != torch.float64
            or phase.device != f0.device or tuple(phase.shape) != (f0.shape[0], 1, f0.shape[1]*generator.upp)):
        raise ValueError('显式相位必须是同设备float64整句相位切片[B,1,T*upp]')
    source = source_filter.excitation(parameters, f0, voiced, mask, phase, vocoder_noise,
        source_hop=generator.upp, source_sample_rate=generator.source_sr)
    waveform = vocoder.forward_with_source(mel, f0, source)
    return waveform*mask.repeat_interleave(source_filter.hop, 1)

