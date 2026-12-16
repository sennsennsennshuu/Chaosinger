"""原生歌声推理：按完整权重摘要绑定后续训练的演唱层，不修改训练断点。"""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F
from deployment.contracts import relative_path, sha256_file
from modules.neural.residual_decoder import ResidualDecoder
from modules.neural.transition_head import TransitionHead
from inference.performance import apply_transition


def load_performance(singer):
    """使用模型配对确定唯一执行路径；匹配的正式版本缺件时明确报错，禁止悄悄回到旧解码器。"""
    return load_bound_performance(singer.v_payload['checkpoint_sha256'], singer.a_payload['checkpoint_sha256'],
                                  singer.acoustic.config.model.hidden_size, singer.a_payload['speakers'],
                                  singer.device, variance_width=singer.variance.config.model.hidden_size)


def load_bound_performance(var_sha, aco_sha, width, speakers, device, *, variance_width=None):
    """原生推理和导出共享同一份绑定。单组件导出只缺另一张图，组装时还会检查双图摘要。"""
    import json
    manifest = relative_path('configs/performance.json')
    if not manifest.is_file():
        return None
    binding = json.loads(manifest.read_text(encoding='utf-8'))
    if (not (var_sha or aco_sha) or (var_sha is not None and var_sha != binding['var'])
            or (aco_sha is not None and aco_sha != binding['aco'])):
        return None
    source = relative_path(binding['file'])
    digest = sha256_file(source)
    if digest != binding['sha256']:
        raise ValueError('演唱层文件摘要不匹配')
    if variance_width is not None and width != variance_width:
        raise ValueError('演唱层要求 VAR 和 ACO 维数一致')
    return PerformanceRenderer(source, digest, binding, width, speakers, device)


def band_levels(mel):
    """按功率求 16 个频带的对数振幅；保留原有频域细节，不对时间轴做平滑。"""
    # 显式保留所有前导轴。旧 ONNX 导出器处理负轴 unflatten 时会改写复用的
    # -1 常量，导致同图 mel2ph 的动态 Expand 意外变成固定的 2×2。
    return .5 * torch.logsumexp(2 * mel.reshape(*mel.shape[:-1], 16, 8), dim=-1)


class SpeakerEnvelope(torch.nn.Module):
    """仅使用训练集拟合出的系数修正歌手谱包络，显式保护休止、补帧和身份混合。"""

    def __init__(self, params, width, speaker, device):
        super().__init__()
        self.speaker = speaker
        # 末层内容、16 个频带、清浊、连续音高的有声部分和音素内位置。
        size = width + 19
        shapes = {'center': (size,), 'std': (size,), 'weight': (size, 16), 'bias': (16,)}
        for name, shape in shapes.items():
            t = params[name]
            if t.shape != shape or t.dtype != torch.float32 or not torch.isfinite(t).all():
                raise ValueError('歌手频带参数无效：' + name)
            if name == 'std' and (t <= 0).any():
                raise ValueError('歌手频带标准差必须大于零')
            self.register_buffer(name, t.to(device))

    def forward(self, hidden, mean, mel, batch, prediction):
        strength = (batch['speaker_id'] == self.speaker).float()
        if 'speaker_strength' in batch:
            strength = strength * batch['speaker_strength']
        valid = batch['frame_mask'] & ~batch['note_rest']
        weight = strength[:, None, None] * valid[..., None]
        levels = band_levels(mean)
        features = torch.cat((hidden, levels, prediction['voiced'][..., None].float(),
                              prediction['f0'][..., None] / 440., batch['phone_phase'][..., None]), -1)
        z = ((features - self.center) / self.std).clamp(-4., 4.)
        gain = (z @ self.weight + self.bias).clamp(-.7, .7)
        # 只在频率方向插值。残差负责补充局部纹理，不能顺带把整组谐波一起推响或压低。
        smooth = F.interpolate(gain.flatten(0, 1)[:, None], size=128,
                               mode='linear', align_corners=False).reshape_as(mel)
        anchored = mel + (levels - band_levels(mel)).repeat_interleave(8, 2) + smooth
        if 'speaker_strength' not in batch:
            return torch.where(weight.bool(), anchored, mel)
        if torch.onnx.is_in_onnx_export():
            # 与 lerp 相同地从较近的端点计算，0% 与 100% 都不会产生额外舍入。
            return torch.where(weight < .5, mel + weight * (anchored - mel),
                               anchored - (1. - weight) * (anchored - mel))
        return torch.lerp(mel, anchored, weight)


class PerformanceRenderer:
    def __init__(self, source, digest, binding, width, speakers, device):
        bundle = torch.load(source, map_location='cpu', weights_only=True)
        if (bundle.get('format') != 'chaosinger.performance.2'
                or bundle.get('var') != binding['var'] or bundle.get('aco') != binding['aco']):
            raise ValueError('演唱修复包与实际 VAR/ACO 断点不匹配')
        if width != bundle['hidden_size']:
            raise ValueError('修复包与实际模型维数不符')
        self.transition = TransitionHead(width)
        self.decoder = ResidualDecoder(width)
        for key, module in [('transition', self.transition), ('decoder', self.decoder)]:
            params = bundle[key]
            for name, t in module.state_dict().items():
                value = params[name]
                if value.shape != t.shape or value.dtype != t.dtype or not torch.isfinite(value).all():
                    raise ValueError('修复包权重无效：'+name)
            module.load_state_dict(params, strict=True)
            module.requires_grad_(False).eval().to(device)
        self.scale = float(bundle['scale'])
        if not math.isfinite(self.scale) or not 0. <= self.scale <= 1.:
            raise ValueError('残差比例无效')
        self.sha = digest
        speaker = bundle['speaker']
        if speaker not in speakers:
            raise ValueError('演唱层与音色表不匹配')
        self.envelope = SpeakerEnvelope(bundle['envelope'], width, speakers[speaker], device).eval()

    def predict(self, singer, plan):
        return apply_transition(singer.variance, self.transition, plan.batch, plan.overrides)

    def render(self, a, s, p, noise):
        return render_performance(a, s, p, noise, self.decoder, self.scale, self.envelope)


def render_performance(a, s, p, noise, decoder, scale, envelope):
    """两种执行后端共用八步解码；没有目标歌手时，图内无需携带该歌手的包络参数。"""
    out = a.render_external(s, p['f0'], p['voiced'], p['condition_state'])
    who = a._speaker_condition(s['speaker_id'], s.get('speaker_strength'))
    change, residual = decoder.generate(out['flow_hidden'], out['coarse_normalized_mel'],
        out['code'], who, s['frame_mask'], noise, steps=8)
    mean = out['coarse_mel'] + change
    out['mel'] = mean + scale * residual
    if envelope is not None:
        out['mel'] = envelope(out['flow_hidden'], mean, out['mel'], s, p)
    cfg = a.config.model
    out['normalized_mel'] = ((out['mel']-cfg.mel_mean)/cfg.mel_std)*s['frame_mask'][...,None]
    return out
