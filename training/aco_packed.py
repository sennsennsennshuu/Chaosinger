"""单卡 BF16 训练使用的 ACO 紧凑前向，模型接口仍使用完整的 [B,T,...] 时轴。

只替换实例的 render_external 与单步 training_loss。谱面编码、成对增益的
随机数快照、共享状态抖动以及多步积分继续由原模型编排。布局仅在本次
前向和相应的反向重算期间存活，不向模型注册新参数、缓冲或子模块。
"""
from __future__ import annotations

import math
from types import MethodType

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from basics.contract import validate_state
from modules.neural.blocks import apply_mask
from modules.neural.flow import ResidualFlow
from training.var_packed import _Layout


def _can_pack(module, mask):
    """仅允许非空、从第零帧开始且只在尾部补齐的句子进入变长内核。"""
    if (not module.training or not torch.is_grad_enabled() or torch.compiler.is_compiling()
            or torch.onnx.is_in_onnx_export() or torch.jit.is_tracing()
            or not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
            or mask.ndim != 2 or not mask.numel() or not mask.is_cuda
            or not torch.is_autocast_enabled('cuda')
            or torch.get_autocast_dtype('cuda') != torch.bfloat16
            or not torch.backends.cuda.is_flash_attention_available()
            or torch.cuda.get_device_capability(mask.device)[0] < 8
            or (torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1)):
        return False
    # 内部空洞不能挤掉，否则会改变卷积的物理距离。合并两个条件只同步一次。
    return not bool((~mask[:, 0]).any() | (mask[:, 1:] & ~mask[:, :-1]).any())


def _pack(x, plan):
    return x.flatten(0, 1).index_select(0, plan.flat)


def _restore(x, plan, mask):
    # 先做输出投影再填零，不能让线性层偏置或 Softplus 重新点亮补齐区。
    full = x.new_zeros(mask.numel(), x.shape[-1])
    return full.index_copy_(0, plan.flat, x).view(*mask.shape, x.shape[-1])


def _keep_layers(limit, x):
    """每层按有效帧数乘实际宽度计费，向下取整，三段共用同一份预算。"""
    return int(limit * 21 * 384 // (x.shape[0] * x.shape[1]))


def _block(plan, layer, x, code, identity, projection):
    # 原布局通过 var_kernels 执行 SwiGLU 和逐句变长注意力，同时保留
    # 逐句 DropPath、RoPE 原位置和句间卷积隔离。物理状态在每层入口注入。
    x = plan.block(layer, x, code)
    if projection is None:
        return x
    # 发声器每层 norm_out 之后还有独立的歌手 FiLM。先按句投影，再按行
    # 展开到有效帧；先在原投影精度计算系数，展开时用残差精度累加梯度。
    scale, shift = projection(identity.to(x.dtype)).chunk(2, -1)
    gain = (1. + .25 * scale.tanh()).to(x.dtype)
    bias = (.25 * shift.tanh()).to(x.dtype)
    return x * gain.index_select(0, plan.row) + bias.index_select(0, plan.row)


def _stack(plan, layers, x, code, keep, *, identity=None, projections=None):
    """按层重算超预算部分，显式传入层和身份投影，反向不捕获循环末值。"""
    for index, layer in enumerate(layers):
        projection = None if projections is None else projections[index]
        if index < keep:
            x = _block(plan, layer, x, code, identity, projection)
        else:
            x = checkpoint(_block, plan, layer, x, code, identity, projection,
                           use_reentrant=False, preserve_rng_state=True)
    return x


def _render_external(self, batch, f0, voiced, state, *, noise=None, steps=0, state_jitter=None):
    """保留 AcousticSinger 的输入检查和输出时轴，仅压紧逐帧计算。"""
    mask = batch['frame_mask']
    if not _can_pack(self, mask):
        return self._aco_dense_render(batch, f0, voiced, state, noise=noise, steps=steps,
                                      state_jitter=state_jitter)
    validate_state(state, mask)
    if (f0.shape != mask.shape or not f0.is_floating_point() or voiced.shape != mask.shape
            or voiced.dtype != torch.bool or f0.device != mask.device or voiced.device != mask.device):
        raise ValueError('ACO需要同设备浮点f0[B,T]、bool voiced[B,T]与32维状态')
    # 与原入口检查相同的三种非法值，合并归约以免反复等待设备标量。
    if (~torch.isfinite(f0) | (f0 < 0.) | ((f0 <= 0.) & voiced & mask)).any():
        raise ValueError('F0必须有限且非负，有声有效帧必须严格为正')

    # 谱面使用独立的音素轴。先完成原有对齐展开，再利用帧掩码压紧。
    content, _ = self.encode_score(batch)
    voiced = voiced & mask
    f0 = torch.where(voiced, f0.float(), 0.)
    code = state.float()
    # 成对增益已在外层抽好同一个增量。直接调用本入口时仍需自行抽样，
    # 并保留前五个物理轴和未经修改的原始监督张量。
    delta = self._sample_state_jitter(state, mask) if state_jitter is None else state_jitter
    if delta is not None:
        if delta.shape != state.shape or delta.device != state.device:
            raise ValueError('共享 state_jitter 必须与物理状态同设备同形')
        code = torch.cat((code[..., :5], (code[..., 5:] + delta[..., 5:]).clamp(-1., 1.)), -1)
    code = apply_mask(code, mask)

    states, phonator = self.state_encoder.layers, self.phonator.layers
    first = states[0] if len(states) else phonator[0]
    plan = _Layout(mask, first.depthwise.padding[0], first.attention, torch.bfloat16)
    x = _pack(content, plan)
    condition = _pack(code, plan).to(x.dtype)
    features = _pack(self.conditioning_features(f0, voiced), plan)
    acoustic = self.conditions(features.to(x.dtype))
    identity = self._speaker_condition(batch['speaker_id'], batch.get('speaker_strength'))
    if len(self.identity_phonator) != len(phonator):
        raise ValueError('身份FiLM必须与真实发声器逐层对应')
    if identity.shape != (mask.shape[0], x.shape[-1]):
        raise ValueError('身份必须为同batch、同宽度的[B,D]/[B,1,D]/[B,T,D]')
    x = x + acoustic + self.identity_acoustic(identity).to(x.dtype).index_select(0, plan.row)
    keep = _keep_layers(self._aco_limit, x)
    x = _stack(plan, states, x, condition, keep)
    x = _stack(plan, phonator, x, condition, keep - len(states),
               identity=identity, projections=self.identity_phonator)

    # 积分、宏观包络、微观声源和损失都对外保留完整时轴。主干与 Flow
    # 的身份投影独立，后者只加到 flow_hidden，不能改变粗 Mel 及声源头。
    hidden = _restore(x, plan, mask)
    flow_hidden = apply_mask(hidden + self.identity_flow(identity)[:, None].to(hidden.dtype), mask)
    coarse = _restore(self.mel(x).float(), plan, mask)
    normalized = coarse
    if steps:
        if noise is None:
            raise ValueError('可重复Flow终点必须显式给Mel网格noise')
        normalized = self.flow.endpoint(coarse, flow_hidden, code, mask, noise, steps=steps)
    m = self.config.model
    mel = apply_mask(normalized * m.mel_std + m.mel_mean, mask)
    macro = _restore(F.softplus(self.macro_env(x).float()), plan, mask)
    return {'mel': mel, 'normalized_mel': normalized,
            'coarse_mel': apply_mask(coarse * m.mel_std + m.mel_mean, mask),
            'coarse_normalized_mel': coarse, 'hidden': hidden, 'flow_hidden': flow_hidden,
            'code': code, 'state': code, 'condition_state': code, 'f0': f0, 'voiced': voiced,
            'source_filter': _restore(self.source_filter(x).float(), plan, mask),
            'macro_env': macro, 'macro_pos_env': macro[..., 0::3],
            'macro_neg_env': macro[..., 1::3], 'macro_rms_env': macro[..., 2::3]}


class _SingleStep:
    """只供原 ResidualFlow.training_loss 使用的局部视图。

    原损失只读取 t0 和调用一次 velocity。因此所有校验、完整网格噪声、
    每句时间抽样、无监督目标净化、主干梯度缩放和返回分量都能直接复用。
    视图不挂在模型上，也无需临时替换真实 Flow 的任何积分方法。
    """

    def __init__(self, flow):
        self.flow = flow
        self.t0 = flow.t0

    def velocity(self, x, time, hidden, coarse, code, mask):
        # 此处收到的是模型可见帧，绝不能用 loss_mask 压紧。前文虽无直接
        # 监督，仍要作为注意力和卷积的输入，并接收从目标句传回的梯度。
        flow = self.flow
        # 原损失已校验监督和目标。非标准条件形状在这里交还原速度函数，
        # 保持原报错顺序，也避免展平后把不同句子或时间维错误地对齐。
        if any(not isinstance(value, torch.Tensor) or value.ndim != 3 or value.shape[:2] != mask.shape
               for value in (x, coarse, hidden, code)):
            return flow.velocity(x, time, hidden, coarse, code, mask)
        layers = flow.sequence.layers
        first = layers[0]
        plan = _Layout(mask, first.depthwise.padding[0], first.attention, torch.bfloat16)
        content = flow.input(_pack(x, plan)) + flow.coarse(_pack(coarse, plan)) + _pack(hidden, plan)
        content = content + flow.time(time).to(content.dtype).index_select(0, plan.row)
        keep = _keep_layers(flow._aco_limit, content) - flow._aco_prefix
        sequence = _stack(plan, layers, content, _pack(code, plan), keep)
        return _restore(flow.output(sequence), plan, mask)


def _training_loss(self, target, coarse, hidden, code, mask, *, loss_mask=None,
                   backbone_grad=1., return_components=False):
    if _can_pack(self, mask) and len(self.sequence.layers):
        return ResidualFlow.training_loss(_SingleStep(self), target, coarse, hidden, code, mask,
            loss_mask=loss_mask, backbone_grad=backbone_grad, return_components=return_components)
    return self._aco_dense_loss(target, coarse, hidden, code, mask, loss_mask=loss_mask,
                                backbone_grad=backbone_grad, return_components=return_components)


def install_packed(model, *, limit):
    """就地安装训练路径，返回原实例。重复安装更新预算，不重复包裹方法。

    limit 是可免重算的等价帧数，基准为 3 层状态、12 层发声器和 6 层
    单步 Flow，每层 384 维。零表示这三段全重算。音素编码器和 Heun
    积分沿用独立策略，不改写模型或配置中的任何 checkpoint 开关。
    """
    # 调用方按显存比例折算后可以有小数，统一在换算成完整层数时向下取整。
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0:
        raise ValueError('ACO 免重算等价帧数 limit 必须为有限非负数')
    flow = model.flow
    prefix = len(model.state_encoder.layers) + len(model.phonator.layers)
    if not hasattr(model, '_aco_dense_render'):
        model._aco_dense_render = model.render_external
        model.render_external = MethodType(_render_external, model)
    if not hasattr(flow, '_aco_dense_loss'):
        flow._aco_dense_loss = flow.training_loss
        flow.training_loss = MethodType(_training_loss, flow)
    model._aco_limit = flow._aco_limit = limit
    flow._aco_prefix = prefix
    return model
