"""原冻结 PCNSF 的变长整句批处理候选；默认不接入现行训练。

每个带偏置卷积后清除真实句长之外的激活，重现各句独立零边界；不能
仅在最终波形处裁切。MiniNSF 相位和声门插值复用原函数，先复制句末
条件到临时扩展区，避免短句末帧错误地向 padding 的零 F0/系数扫频。
不拥有或复制权重，不更改原模型、核算法、精度、损失或监督。
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from modules.neural.acoustic_waveform import render_acoustic_waveform
from modules.nsf_hifigan.models import Generator, ResBlock1, LRELU_SLOPE
from modules.vocoders.pc_nsf import PCNSFHiFiGAN


def _conv_matches(layer, channels, kernel, stride=1, dilation=1, *, transpose=False):
    expected_type = nn.ConvTranspose1d if transpose else nn.Conv1d
    padding = (kernel - stride) // 2 if transpose else (kernel * dilation - dilation) // 2
    return (type(layer) is expected_type and (layer.in_channels, layer.out_channels) == channels
            and layer.kernel_size == (kernel,) and layer.stride == (stride,)
            and layer.padding == (padding,) and layer.dilation == (dilation,)
            and layer.groups == 1 and layer.padding_mode == 'zeros' and layer.bias is not None
            and (not transpose or layer.output_padding == (0,))
            and not hasattr(layer, 'weight_g') and not hasattr(layer, 'weight_v'))


def packed_support_reason(vocoder):
    """只接受已明确检查的原架构；未知模块/随机生成器一律走原逐句路径。"""
    if type(vocoder) is not PCNSFHiFiGAN:
        return '不是原 PCNSFHiFiGAN wrapper'
    g = vocoder.generator
    if (type(g) is not Generator or g.training or not g.mini_nsf
            or g.noise_sigma not in (None, 0, 0.) or 'forward' in g.__dict__
            or g._forward_hooks or g._forward_pre_hooks):
        return '生成器不是已验证的冻结确定性 MiniNSF'
    if (vocoder.spec.sample_rate, vocoder.spec.hop_size, vocoder.spec.num_mels) != (44100, 512, 128):
        return '声码器时基/频带不是明确支持的版本'
    if g.upp != 64 or g.source_sr != 5512.5 or g.num_upsamples != 5 or g.num_kernels != 3:
        return '内部相位/层数不匹配'
    if any(p.requires_grad or p.dtype != torch.float32 for p in g.parameters()):
        return '仅支持原 FP32 冻结权重'
    if not _conv_matches(g.conv_pre, (128, 512), 7):
        return 'conv_pre 不匹配'
    rates, kernels = (8, 8, 2, 2, 2), (16, 16, 4, 4, 4)
    if len(g.ups) != 5 or len(g.resblocks) != 15:
        return '上采样/残差层数不匹配'
    channels = 512
    for stage, (rate, kernel) in enumerate(zip(rates, kernels, strict=True)):
        if not _conv_matches(g.ups[stage], (channels, channels // 2), kernel, rate, transpose=True):
            return f'第 {stage} 级反卷积不匹配'
        channels //= 2
        for j, residual_kernel in enumerate((3, 7, 11)):
            block = g.resblocks[stage * 3 + j]
            if (type(block) is not ResBlock1 or len(block.convs1) != 3 or len(block.convs2) != 3
                    or 'forward' in block.__dict__ or block._forward_hooks or block._forward_pre_hooks):
                return '残差块类型/调用契约不匹配'
            for a, b, dilation in zip(block.convs1, block.convs2, (1, 3, 5), strict=True):
                if (not _conv_matches(a, (channels, channels), residual_kernel, dilation=dilation)
                        or not _conv_matches(b, (channels, channels), residual_kernel)):
                    return '残差块卷积契约不匹配'
    if (not _conv_matches(g.source_conv, (1, 128), 1)
            or not _conv_matches(g.conv_post, (16, 1), 7)):
        return '激励注入或后处理卷积不匹配'
    return None


def _lengths(lengths, batch, frames):
    """长度由 CPU 批元数据提供，不在每一层把 CUDA 张量取回主机。"""
    if isinstance(lengths, torch.Tensor):
        if lengths.device.type != 'cpu' or lengths.ndim != 1 or lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError('lengths 必须为 CPU 整数一维张量或 Python 整数序列')
        lengths = lengths.tolist()
    else:
        lengths = list(lengths)
    if len(lengths) != batch or any(type(n) is not int or n < 1 or n > frames for n in lengths):
        raise ValueError('真实句长必须逐句为正且不超过输入时间轴')
    return lengths


def _mask(lengths, width, device):
    counts = torch.tensor(lengths, device=device, dtype=torch.long)
    return torch.arange(width, device=device)[None, None, :] < counts[:, None, None]


def _clean(value, visible):
    # masked_fill 而非乘零：未使用的 padding 即使是 NaN 也不能污染有效区域。
    return value.masked_fill(~visible, 0.)


def _extend_last(value, lengths):
    """在临时张量内重复每句末帧，保留源参数到末帧的真实梯度。"""
    shape = value.shape
    ends = torch.tensor(lengths, device=value.device, dtype=torch.long)[:, None] - 1
    index = torch.minimum(torch.arange(shape[1], device=value.device)[None], ends)
    if value.ndim > 2:
        index = index.reshape(*index.shape, *([1] * (value.ndim - 2))).expand_as(value)
    return value.gather(1, index)


def _record(stats, name, amount=1, reason=None):
    if stats is not None:
        stats[name] = stats.get(name, 0) + amount
        if reason is not None:
            stats['fallback_reason'] = reason


def _budget_reason(mel, lengths, *, max_batch_size, max_padded_frames, cuda_reserve_bytes):
    for name, value in (('max_batch_size', max_batch_size), ('max_padded_frames', max_padded_frames),
                        ('cuda_reserve_bytes', cuda_reserve_bytes)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} 必须为正整数')
    if len(lengths) > max_batch_size or len(lengths) * max(lengths) > max_padded_frames:
        return '调用批次超过显式整句工作集预算'
    if mel.device.type == 'cuda':
        # mem_get_info 不包含当前 PyTorch allocator 已保留但未使用的可复用
        # block。仅看驱动空闲量会把可运行长句误判成回退，并重复保留重图。
        # 碎片化仍由既有OOM二分处理，不能据此宣称预算严格保证不会OOM。
        reusable = max(0, torch.cuda.memory_reserved(mel.device) - torch.cuda.memory_allocated(mel.device))
        if torch.cuda.mem_get_info(mel.device)[0] + reusable < cuda_reserve_bytes:
            return '当前 CUDA 可用及可复用显存低于保留线'
    return None


def _packed_generator(g, mel, f0, lengths, source, *, compact_vjp=False):
    """逐层使用原卷积模块与原运算顺序，真实边界之外每层重新归零。"""
    if compact_vjp:
        # 冻结权重的输入导数不依赖前向输入值；保存形状与权重即可真实反传。
        # 这项候选必须单独通过原VJP门槛，不能据此跳过任何卷积或波形目标。
        from modules.vocoders.pc_nsf_frozen_vjp import frozen_conv, frozen_leaky_relu
        convolution, activation = frozen_conv, frozen_leaky_relu
    else:
        convolution, activation = lambda layer, value: layer(value), F.leaky_relu
    width, current_lengths = mel.shape[1], lengths
    visible = _mask(current_lengths, width, mel.device)
    x = convolution(g.conv_pre, _clean(mel.transpose(1, 2), visible))
    x = _clean(x, visible)
    if source is None:
        # 重复末帧使原 source_phase 中 ds0 在每句真实末帧为零。
        source = g.fastsinegen(_extend_last(f0, lengths))
    source = _clean(source, _mask([n * g.upp for n in lengths], width * g.upp, mel.device))
    for stage, rate in enumerate((8, 8, 2, 2, 2)):
        x = activation(x, LRELU_SLOPE)
        x = convolution(g.ups[stage], x)
        current_lengths = [n * rate for n in current_lengths]
        visible = _mask(current_lengths, x.shape[-1], x.device)
        x = _clean(x, visible)
        if stage == 1:
            # source_conv 带偏置，同样不能把短句 padding 的偏置送入下一层。
            x = _clean(x + _clean(convolution(g.source_conv, source), visible), visible)
        combined = None
        for j in range(g.num_kernels):
            value = x
            block = g.resblocks[stage * g.num_kernels + j]
            for c1, c2 in zip(block.convs1, block.convs2, strict=True):
                branch = activation(value, LRELU_SLOPE)
                branch = _clean(convolution(c1, branch), visible)
                branch = activation(branch, LRELU_SLOPE)
                branch = _clean(convolution(c2, branch), visible)
                value = _clean(branch + value, visible)
            if combined is None:
                combined = value
            else:
                # 保留原实现 xs += 的归约顺序，不改成 stack/mean。
                combined += value
        x = combined / g.num_kernels
    # 原生成器最后 leaky_relu 没有传 .1，必须保留 PyTorch 的默认 .01。
    x = activation(x)
    x = _clean(convolution(g.conv_post, x), visible)
    return _clean(torch.tanh(x), visible)[:, 0, :]


def _validate(vocoder, mel, f0, lengths, source):
    if not isinstance(mel, torch.Tensor) or mel.ndim != 3:
        raise ValueError('mel 必须为 [B,T,M]')
    if not isinstance(f0, torch.Tensor) or f0.shape != mel.shape[:2]:
        raise ValueError('f0 必须为与 mel 对齐的 [B,T]')
    lengths = _lengths(lengths, mel.shape[0], mel.shape[1])
    if (mel.shape[-1] != vocoder.spec.num_mels or not mel.is_floating_point()
            or not f0.is_floating_point() or mel.device != vocoder.device or f0.device != mel.device):
        raise ValueError('mel/F0 的类型、设备或频带与声码器不一致')
    visible = _mask(lengths, mel.shape[1], mel.device)[:, 0]
    # 仅校验每句原范围，padding 并不属于原始录音输入；条件交给原检查门控。
    vocoder._check_numeric(torch.isfinite(mel).masked_fill(~visible[..., None], True).all()
                          & torch.isfinite(f0).masked_fill(~visible, True).all(),
                          ValueError, 'mel/f0 包含 NaN 或 Inf')
    vocoder._check_numeric((~((f0 < 0) | (f0 >= vocoder.spec.sample_rate / 2)) | ~visible).all(),
                          ValueError, 'f0 必须为 [0, Nyquist) Hz；清音使用 0')
    if source is not None:
        expected = (mel.shape[0], 1, mel.shape[1] * vocoder.generator.upp)
        if (not isinstance(source, torch.Tensor) or tuple(source.shape) != expected
                or not source.is_floating_point() or source.device != mel.device):
            raise ValueError('source 必须为原设备浮点 [B,1,T*upp]')
        keep = _mask([n*vocoder.generator.upp for n in lengths], source.shape[-1], mel.device)
        vocoder._check_numeric(torch.isfinite(source).masked_fill(~keep, True).all(),
                              ValueError, 'source 包含 NaN 或 Inf')
    return lengths


def _eager(vocoder, mel, f0, lengths, source, stats, reason):
    """架构/预算不支持时真正调用原 wrapper 逐句，不以近似实现冒充回退。"""
    _record(stats, 'eager_sentences', len(lengths), reason=reason)
    width, hop = mel.shape[1], vocoder.spec.hop_size
    outputs = []
    for i, n in enumerate(lengths):
        if source is None:
            audio = vocoder(mel[i:i+1, :n], f0[i:i+1, :n])
        else:
            audio = vocoder.forward_with_source(mel[i:i+1, :n], f0[i:i+1, :n],
                                                source[i:i+1, :, :n*vocoder.generator.upp])
        outputs.append(F.pad(audio, (0, (width-n)*hop)))
    return torch.cat(outputs, dim=0)


def packed_pc_nsf(vocoder, mel, f0, lengths, *, source=None, stats=None,
                  max_batch_size=8, max_padded_frames=8192, cuda_reserve_bytes=1024**3,
                  allow_unverified=False, compact_vjp=False):
    """返回 [B,Tmax*hop] 波形，真实每句之外为零；未改变损失频率/分母。

    该候选未过 CPU/GPU 数值门槛，默认必须回到原 eager；仅独立研发验证
    显式 allow_unverified=True 才执行候选，禁止用于当前正式训练。
    source 是原内部采样率激励，可对它求 VJP。未知架构、非零噪声、预算不
满足时逐句调用原 eager。CUDA OOM 原样抛给调用方既有有界恢复协议，
不在持有失败图的栈上盲重试、不隐式启用 CPU offload。
"""
    lengths = _validate(vocoder, mel, f0, lengths, source)
    if allow_unverified is not True:
        return _eager(vocoder, mel, f0, lengths, source, stats, '候选未通过数值准入，默认保留 eager')
    reason = packed_support_reason(vocoder) or _budget_reason(mel, lengths,
        max_batch_size=max_batch_size, max_padded_frames=max_padded_frames,
        cuda_reserve_bytes=cuda_reserve_bytes)
    if reason is not None:
        return _eager(vocoder, mel, f0, lengths, source, stats, reason)
    with torch.autocast(device_type=mel.device.type, enabled=False):
        audio = _packed_generator(vocoder.generator, mel.float(), f0.float(), lengths,
                                  None if source is None else source.float(), compact_vjp=compact_vjp)
    vocoder._check_numeric(torch.isfinite(audio).all(), RuntimeError, 'PC-NSF 输出包含 NaN 或 Inf')
    _record(stats, 'packed_calls')
    if compact_vjp:
        _record(stats, 'compact_vjp_calls')
    _record(stats, 'packed_sentences', len(lengths))
    return audio


def frozen_packed_forward(vocoder, mel, f0, source, lengths, **options):
    """主线接线别名；source 必须由主线按各句真实末帧延伸后生成。

与 packed_pc_nsf 完全同实现，仅保留调用方指定的位置参数顺序。
本入口不重复相位或残差运算，也不接管损失、VJP分母及工作集恢复。
"""
    return packed_pc_nsf(vocoder, mel, f0, lengths, source=source, **options)


def packed_acoustic_waveform(vocoder, source_filter, parameters, mel, f0, voiced, mask,
                             lengths, *, stats=None, max_batch_size=8,
                             max_padded_frames=8192, cuda_reserve_bytes=1024**3,
                             allow_unverified=False):
    """复用原 revision2 声门补充与相位的整句变长渲染，不接管外层梯度边界。

原 render_residual 的 next-frame 系数插值在各句末重复末帧；先延伸条件
再调用原函数，保留其频率、限带、归一化、扫频和相位公式全部原样。
调用者仍负责 source_only 的 hidden/Mel/F0 detach 与原逐句损失分母。
"""
    lengths = _validate(vocoder, mel, f0, lengths, None)
    if (parameters.shape != (*mel.shape[:2], 8) or voiced.shape != f0.shape
            or mask.shape != f0.shape or voiced.dtype != torch.bool or mask.dtype != torch.bool
            or any(t.device != mel.device for t in (parameters, voiced, mask))):
        raise ValueError('声门参数/清浊/掩码与 mel 的真实批次不匹配')
    reason = packed_support_reason(vocoder)
    if allow_unverified is not True:
        reason = '候选未通过数值准入，默认保留 eager'
    if source_filter.revision != 2:
        reason = '声门不是明确支持的 revision2'
    reason = reason or _budget_reason(mel, lengths, max_batch_size=max_batch_size,
        max_padded_frames=max_padded_frames, cuda_reserve_bytes=cuda_reserve_bytes)
    if reason is not None:
        _record(stats, 'eager_sentences', len(lengths), reason=reason)
        outputs=[]
        for i, n in enumerate(lengths):
            audio=render_acoustic_waveform(vocoder, source_filter, parameters[i:i+1,:n],
                mel[i:i+1,:n], f0[i:i+1,:n], voiced[i:i+1,:n], mask[i:i+1,:n])
            outputs.append(F.pad(audio,(0,(mel.shape[1]-n)*vocoder.spec.hop_size)))
        return torch.cat(outputs,0)
    with torch.autocast(device_type=mel.device.type, enabled=False):
        f0_ext = _extend_last(f0.float(), lengths)
        phase = vocoder.generator.source_phase(f0_ext)
        carrier = torch.sin(2. * math.pi * phase).to(f0_ext.dtype)
        residual = source_filter.render_residual(_extend_last(parameters.float(), lengths), f0_ext,
            _extend_last(voiced, lengths), _extend_last(mask, lengths), phase,
            source_hop=vocoder.generator.upp, source_sample_rate=vocoder.generator.source_sr)
        source = carrier + residual[:, None, :].to(carrier.dtype)
        return packed_pc_nsf(vocoder, mel, f0, lengths, source=source, stats=stats,
            max_batch_size=max_batch_size, max_padded_frames=max_padded_frames,
            cuda_reserve_bytes=cuda_reserve_bytes, allow_unverified=allow_unverified)
