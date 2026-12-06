"""统一神经模型的真实 ONNX 发布器。

只读严格 checkpoint，不包含训练后验、语料或开发配置。声学图保持整句注意力、
声乐控制及显式噪声驱动的 Heun 流；时长头与声学输出共享同一次编码。
导出后先转换累积最大值、清理可见名称，再通过 checker 与 CPU ORT 多轴验证，
最后原子提交目录。张量接口由本项目公开清单及注册表明确约束。
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
from typing import Any
import uuid
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from basics.config import PROJECT_ROOT, project_path
from basics.controls import CATEGORIES, CONTINUOUS, CONTROL_DIM, CONTROL_SEMANTICS, registration_control, registry_hash, REGISTRATION_STRENGTHS
from deployment.native import sha256_file
from modules.neural.blocks import apply_mask
from modules.neural.model import NeuralSinger, state_code
from utils.progress import Progress


OPSET = 18
_EXPORT_LOCK = threading.RLock()
_BATCH_FIELDS = ('tokens', 'mel2ph', 'speaker_id', 'language_id', 'frame_mask',
                 'note_midi', 'note_rest', 'note_phase', 'phone_phase', 'note_duration')
_OVERRIDE_FIELDS = ('controls', 'control_mask', 'registration_strengths', 'registration_mask',
                    'onset', 'onset_mask')
_OUTPUT_NAMES = ('mel', 'f0', 'voiced', 'controls_out', 'registration_out', 'onset_out',
                 'base_cents', 'transition_cents', 'vibrato_cents')


class _AcousticGraph(nn.Module):
    """只包裹可导出计算，不改模型参数；数据合法性由公开输入契约约束。

    用户通过 mel2ph、note_phase、phone_phase 和 note_duration 提供精确时间轴，
    图内不运行训练疑标或自动重写音素时长。随机残差来自外部 noise 张量。
    """

    def __init__(self, model: NeuralSinger, steps: int, use_flow: bool,
                 frozen_speaker: int | None = None):
        super().__init__()
        self.model, self.steps, self.use_flow = model, steps, use_flow
        self.frozen_speaker = frozen_speaker
        self.registration_control_revision = model.config.model.registration_control_revision
        self.override_names = _OVERRIDE_FIELDS
        self.input_names = tuple(name for name in _BATCH_FIELDS
                                 if name != 'speaker_id' or frozen_speaker is None)
        self.input_names += self.override_names + (('noise',) if use_flow else ())

    def forward(self, *arguments):
        values = dict(zip(self.input_names, arguments, strict=True))
        outputs, _ = self._render_inputs(values)
        return outputs

    def _render_inputs(self, values):
        """共享一次内容编码，时长结果与声学结果来自同一模型而非两张图。"""
        if self.frozen_speaker is not None:
            values['speaker_id'] = torch.full_like(values['language_id'], self.frozen_speaker)
        batch = {name: values[name] for name in _BATCH_FIELDS}
        mask = batch['frame_mask']
        content, log_duration = self.model.encode_score(batch)
        code = state_code(self.model.prior(content, mask),
                          registration_control_revision=self.registration_control_revision)
        code = self.model._override(code, {name: values[name] for name in self.override_names})
        rendered = self.model.render(content, code, batch)
        coarse, code = rendered['normalized_mel'], rendered['code']
        normalized = coarse
        if self.use_flow:
            # 与 ResidualFlow.sample 的 Heun 更新逐项相同，只把 RNG 移到图外。
            x, delta = values['noise'], 1. / self.steps
            for index in range(self.steps):
                time = torch.full_like(batch['language_id'], index * delta, dtype=torch.float32)
                v0 = self.model.flow.velocity(x, time, rendered['hidden'], coarse, code, mask)
                proposal = apply_mask(x + delta * v0, mask)
                v1 = self.model.flow.velocity(proposal, time + delta, rendered['hidden'], coarse, code, mask)
                x = apply_mask(x + .5 * delta * (v0 + v1), mask)
            normalized = coarse + x
        mel = apply_mask(normalized * self.model.config.model.mel_std
                         + self.model.config.model.mel_mean, mask)
        outputs = (mel, rendered['f0'], rendered['voiced'], code[..., :CONTROL_DIM],
                code[..., CONTROL_DIM:CONTROL_DIM + 4], code[..., CONTROL_DIM + 4:],
                rendered['base_cents'], rendered['transition_cents'], rendered['vibrato_cents'])
        durations = torch.expm1(log_duration.float().clamp(0, 10)).clamp_min(1e-4) * (batch['tokens'] != 0)
        return outputs, durations


class _UnifiedGraph(_AcousticGraph):
    """唯一发布图，同时输出时长/音高/声学；可选声码器也内联在这张图。

    时长为可选自动分配比例，用户给定的 mel2ph/音符与音素时序仍原样使用。
    不在图内以预测时长重写用户时间轴，也不引入额外的训练模型。
    """

    def __init__(self, model, steps, use_flow, frozen_speaker=None, vocoder=None):
        super().__init__(model, steps, use_flow, frozen_speaker)
        self.vocoder = vocoder
        if vocoder is not None and vocoder.has_noise:
            self.input_names += ('vocoder_noise',)
        self.output_names = _OUTPUT_NAMES + ('durations',) + (('waveform',) if vocoder is not None else ())

    def forward(self, *arguments):
        values = dict(zip(self.input_names, arguments, strict=True))
        outputs, durations = self._render_inputs(values)
        if self.vocoder is None:
            return (*outputs, durations)
        noise = (values['vocoder_noise'],) if self.vocoder.has_noise else ()
        waveform = self.vocoder(outputs[0], outputs[1], *noise)
        return (*outputs, durations, waveform)


class _DurationGraph(nn.Module):
    """导出同一 checkpoint 的时长比例头，不另训或伪造 variance/pitch 模型。"""

    def __init__(self, model: NeuralSinger, frozen_speaker: int | None = None):
        super().__init__()
        self.model, self.frozen_speaker = model, frozen_speaker
        self.input_names = ('tokens', 'language_id') if frozen_speaker is not None else (
            'tokens', 'speaker_id', 'language_id')

    def forward(self, *arguments):
        values = dict(zip(self.input_names, arguments, strict=True))
        tokens = values['tokens']
        speaker = (values['speaker_id'] if self.frozen_speaker is None
                   else torch.full_like(values['language_id'], self.frozen_speaker))
        # 现模型明确在时长头之后注入谱面，故不把无效音高输入塞进图中。
        return self.model.predict_durations(tokens, speaker, values['language_id'],
                                            torch.zeros_like(tokens, dtype=torch.float32), tokens == 0)


class _VocoderGraph(nn.Module):
    """复用真实冻结 PC-NSF 卷积与谐波声源；需要噪声时由调用方提供。"""

    def __init__(self, generator):
        super().__init__()
        if not generator.mini_nsf:
            raise NotImplementedError('当前 ONNX 声码器仅支持已经严格加载的 mini_nsf 版本')
        self.generator = generator
        self.has_noise = generator.noise_sigma is not None and generator.noise_sigma > 0
        self.input_names = ('mel', 'f0') + (('vocoder_noise',) if self.has_noise else ())

    def forward(self, mel, f0, *noise):
        return self._forward_with_optional_source(mel, f0, None, *noise)

    def forward_with_source(self, mel, f0, source, *noise):
        """接收声学图内联计算的激励，不向公开 input_names 增加 source。"""
        return self._forward_with_optional_source(mel, f0, source, *noise)

    def _forward_with_optional_source(self, mel, f0, source, *noise):
        # 两条入口共用原卷积循环；没有外部激励时仍先运行原 fastsinegen，
        # 保留计算顺序、显式噪声和第二级 source_conv 的唯一调用位置。
        g = self.generator
        source = g.fastsinegen(f0) if source is None else source
        x = g.conv_pre(mel.transpose(1, 2))
        if self.has_noise:
            x = x + g.noise_sigma * noise[0]
        for index in range(g.num_upsamples):
            x = g.ups[index](F.leaky_relu(x, .1))
            if index == 1:
                x = x + g.source_conv(source)
            accumulated = g.resblocks[index * g.num_kernels](x)
            for offset in range(1, g.num_kernels):
                accumulated = accumulated + g.resblocks[index * g.num_kernels + offset](x)
            x = accumulated / g.num_kernels
        return torch.tanh(g.conv_post(F.leaky_relu(x)))[:, 0, :]


@contextmanager
def _cummax_symbolic():
    """临时登记占位转换，退出时恢复原登记，不影响训练计算或其它导出器。

    TorchScript 尚不能直接导出本模型的二维整数 cummax。先保留一个有类型
    的占位结点，后处理替换为标准 ONNX Scan；不展开为 T×T 矩阵。
    """
    from torch.onnx import symbolic_helper
    from torch.onnx._internal.torchscript_exporter.registration import registry

    @symbolic_helper.parse_args('v', 'i')
    def symbolic(graph, value, axis):
        if axis != 1 or symbolic_helper._get_tensor_rank(value) != 2:
            raise NotImplementedError('ONNX cummax 转换仅承诺二维整数时间轴 axis=1')
        if value.type().scalarType() != 'Long':
            raise NotImplementedError('ONNX cummax 转换仅承诺 int64 时序索引')
        a, b = graph.op('chaos_export::Cummax', value, outputs=2)
        a.setType(value.type())
        b.setType(value.type())
        return a, b

    def expm1(graph, value):
        # ONNX 无 Expm1。输入来自已夹到 [0,10] 的 float32 时长头；
        # Exp(x)-1 的微小舍入差通过实际动态 ORT 检查约束。
        return graph.op('Sub', graph.op('Exp', value),
                        graph.op('Constant', value_t=torch.tensor(1., dtype=torch.float32)))

    def exp2(graph, value):
        # ONNX Pow 的底数和指数采用相同精度，保留音分转 Hz 的数值合同。
        dtype = torch.float64 if value.type().scalarType() == 'Double' else torch.float32
        return graph.op('Pow', graph.op('Constant', value_t=torch.tensor(2., dtype=dtype)), value)

    functions = {'aten::cummax': symbolic, 'aten::expm1': expm1, 'aten::exp2': exp2}
    with _EXPORT_LOCK:
        previous = {}
        for name, function in functions.items():
            group = registry.get_function_group(name)
            previous[name] = group.get(OPSET) if group and group._functions.overridden(OPSET) else None
            torch.onnx.register_custom_op_symbolic(name, function, OPSET)
        try:
            yield
        finally:
            for name, old in previous.items():
                torch.onnx.unregister_custom_op_symbolic(name, OPSET)
                if old is not None:
                    torch.onnx.register_custom_op_symbolic(name, old, OPSET)


def _replace_cummax(model) -> None:
    """O(T) 标准 Scan，同时保持 PyTorch 相等最大值取最后下标的语义。"""
    import onnx
    from onnx import TensorProto as T, helper as h, numpy_helper
    replacement = []
    for serial, node in enumerate(model.graph.node):
        if node.domain != 'chaos_export':
            replacement.append(node)
            continue
        if node.op_type != 'Cummax' or len(node.output) != 2:
            raise ValueError('遇到未实现的 ONNX 占位运算')
        p = f'prefix_scan_{serial}_'
        def constant(name, value):
            return h.make_node('Constant', [], [p + name], value=numpy_helper.from_array(np.asarray(value)))
        replacement.extend([
            h.make_node('Shape', [node.input[0]], [p + 'shape']),
            constant('zero', np.int64(0)), constant('axes', np.array([0], np.int64)),
            h.make_node('Gather', [p + 'shape', p + 'zero'], [p + 'batch']),
            h.make_node('Unsqueeze', [p + 'batch', p + 'axes'], [p + 'batch_shape']),
            h.make_node('ConstantOfShape', [p + 'batch_shape'], [p + 'max_init'],
                        value=numpy_helper.from_array(np.array([np.iinfo(np.int64).min], np.int64))),
            h.make_node('ConstantOfShape', [p + 'batch_shape'], [p + 'index_init'],
                        value=numpy_helper.from_array(np.array([0], np.int64))),
        ])
        body = h.make_graph([
            h.make_node('GreaterOrEqual', ['column', 'previous_max'], ['update']),
            h.make_node('Where', ['update', 'column', 'previous_max'], ['next_max']),
            h.make_node('Where', ['update', 'step', 'previous_index'], ['next_index']),
            h.make_node('Constant', [], ['one'], value=numpy_helper.from_array(np.array(1, np.int64))),
            h.make_node('Add', ['step', 'one'], ['next_step']),
            h.make_node('Identity', ['next_max'], ['scan_max']),
            h.make_node('Identity', ['next_index'], ['scan_index']),
        ], 'prefix_max', [h.make_tensor_value_info(n, T.INT64, [] if n == 'step' else ['batch'])
                          for n in ('previous_max', 'previous_index', 'step', 'column')],
            [h.make_tensor_value_info(n, T.INT64, [] if n == 'next_step' else ['batch'])
             for n in ('next_max', 'next_index', 'next_step', 'scan_max', 'scan_index')])
        replacement.append(h.make_node('Scan', [p + 'max_init', p + 'index_init', p + 'zero', node.input[0]],
            [p + 'final_max', p + 'final_index', p + 'final_step', *node.output],
            body=body, num_scan_inputs=1, scan_input_axes=[1], scan_output_axes=[1, 1]))
    del model.graph.node[:]
    model.graph.node.extend(replacement)
    retained = [item for item in model.opset_import if item.domain != 'chaos_export']
    del model.opset_import[:]
    model.opset_import.extend(retained)


def _sanitize_graph(model, public_names: set[str]) -> None:
    """按结构重新命名全部图引用，清空描述/metadata，拒绝字符串权重与任意文本。

    数值 Tensor 的内容不变；Scan 子图的外层引用通过作用域映射保持一致。
    公开输入输出名来自固定代码白名单，绝不从歌手/数据集名称生成。
    """
    import onnx
    from onnx import AttributeProto as A, TensorProto as T
    counter = [0]
    allowed_text = {b'linear', b'nearest', b'constant', b'reflect', b'edge', b'floor',
                    b'ceil', b'round_prefer_floor', b'round_prefer_ceil', b'half_pixel',
                    b'pytorch_half_pixel', b'align_corners', b'asymmetric', b'NOTSET',
                    b'VALID', b'SAME_UPPER', b'SAME_LOWER', b'none', b'add', b'mul',
                    b'min', b'max'}

    def clear(item):
        for field in ('doc_string', 'metadata_props'):
            if field in item.DESCRIPTOR.fields_by_name:
                item.ClearField(field)

    def tensor(item):
        clear(item)
        if item.data_type == T.STRING or item.string_data:
            raise ValueError('发布 ONNX 不允许字符串权重/常量携带来源信息')
        # 导出阶段只处理内嵌 Tensor，外置权重统一在脱敏之后产生。
        if item.external_data:
            raise ValueError('脱敏之前不允许外部权重引用')

    def visit(graph, outer, top=False):
        clear(graph)
        graph.name = 'inference' if top else 'body'
        mapping = dict(outer)
        local_names = [x.name for x in graph.input] + [x.name for x in graph.initializer]
        local_names += [name for node in graph.node for name in node.output if name]
        for name in local_names:
            counter[0] += 1
            mapping[name] = name if top and name in public_names else f'v{counter[0]}'
        def rename(name):
            if not name:
                return name
            if name not in mapping:
                raise ValueError('ONNX 中存在未绑定的图引用')
            return mapping[name]
        for info in list(graph.input) + list(graph.output) + list(graph.value_info):
            info.name = rename(info.name)
            clear(info)
            for dim in info.type.tensor_type.shape.dim:
                if dim.dim_param and dim.dim_param not in ('batch', 'frames', 'tokens', 'samples'):
                    dim.dim_param = 'dynamic'
        for item in graph.initializer:
            item.name = rename(item.name)
            tensor(item)
        if graph.sparse_initializer:
            raise ValueError('当前发布器未验收稀疏初始化器')
        for node in graph.node:
            counter[0] += 1
            node.name = f'n{counter[0]}'
            clear(node)
            if node.domain not in ('', 'ai.onnx'):
                raise ValueError('发布图包含非标准 ONNX 运算')
            node.input[:] = [rename(name) for name in node.input]
            node.output[:] = [rename(name) for name in node.output]
            for attr in node.attribute:
                clear(attr)
                if attr.type == A.STRING and attr.s not in allowed_text:
                    raise ValueError('ONNX 运算出现未登记的字符串属性')
                if attr.type == A.STRINGS:
                    raise ValueError('ONNX 不允许任意字符串列表属性')
                if attr.type == A.GRAPH:
                    visit(attr.g, mapping)
                if attr.type == A.GRAPHS:
                    for child in attr.graphs:
                        visit(child, mapping)
                if attr.type == A.TENSOR:
                    attr.t.name = ''
                    tensor(attr.t)
                if attr.type == A.TENSORS:
                    for item in attr.tensors:
                        item.name = ''
                        tensor(item)
    clear(model)
    if model.functions or model.training_info:
        raise ValueError('发布图不能携带训练图或未经审查的本地函数')
    model.producer_name, model.producer_version = 'Chaosinger', '2'
    model.domain, model.model_version = '', 2
    visit(model.graph, {}, top=True)
    onnx.checker.check_model(model)


def _example(model, batch_size=1, frames=37, tokens=4, seed=19):
    """合成张量仅用于工程验收，覆盖不同轴及 padding，绝不读取训练语料。"""
    rng = torch.Generator().manual_seed(seed)
    token_values = torch.randint(1, model.phone.num_embeddings, (batch_size, tokens), generator=rng)
    valid = torch.arange(frames)[None] < (frames - torch.arange(batch_size) * min(5, frames // 2))[:, None]
    mapping = torch.arange(frames)[None].expand(batch_size, -1) * tokens // frames + 1
    mapping = torch.where(valid, mapping, 0)
    values = {'tokens': token_values, 'mel2ph': mapping, 'frame_mask': valid,
        'speaker_id': torch.arange(batch_size) % model.speaker.num_embeddings,
        'language_id': torch.arange(batch_size) % model.language.num_embeddings,
        'note_midi': torch.full((batch_size, frames), 65.),
        'note_rest': torch.zeros(batch_size, frames, dtype=torch.bool),
        'note_phase': torch.linspace(0, 1, frames)[None].expand(batch_size, -1).clone(),
        'phone_phase': torch.remainder(torch.arange(frames) * .17, 1)[None].expand(batch_size, -1),
        'note_duration': torch.ones(batch_size, frames),
        'controls': torch.zeros(batch_size, frames, CONTROL_DIM),
        'control_mask': torch.zeros(batch_size, frames, CONTROL_DIM),
        'registration_strengths': torch.zeros(batch_size, frames, 4),
        'registration_mask': torch.zeros(batch_size, frames, 4),
        'onset': torch.full((batch_size, frames), -1, dtype=torch.int64),
        'onset_mask': torch.zeros(batch_size, frames),
        'noise': torch.randn(batch_size, frames, model.config.audio['num_mels'],
                             generator=torch.Generator().manual_seed(seed))}
    # 第二类样例验证用户控制确实穿过图，不只导出未编辑的固定路径。
    if seed % 2 == 0:
        values['control_mask'][..., 3] = .7
        values['controls'][..., 3] = .5
        values['registration_strengths'][...] = torch.tensor([1., 1., 0., .6])
        values['registration_mask'].fill_(1)
        values['onset'].fill_(1)
        values['onset_mask'].fill_(1)
    return values


def _save_onnx_graph(graph, path: Path, *, external_weights: bool = False):
    """默认将完整权重内嵌到单一 ONNX，VAR／ACO 使用相同发布形式。

    保存形式不改变图计算、初始化张量、精度或身份路由。显式外部模式
    只保留给旧包兼容与转换测试，正式导出不再生成 model.weights。
    """
    import onnx
    if external_weights:
        onnx.save_model(graph, str(path), save_as_external_data=True,
                        all_tensors_to_one_file=True, location=path.stem + '.weights',
                        size_threshold=1024)
    else:
        # 同时适用于新导出的内嵌图，以及已读入完整外部数据的旧发布图。
        onnx.external_data_helper.convert_model_from_external_data(graph)
        onnx.save_model(graph, str(path), save_as_external_data=False)


def _export_graph(module, path: Path, example: dict, outputs: tuple[str, ...], *, token_only=False,
                  vocoder=False, external_weights=False):
    """动态轴来自公开契约；图生成、脱敏和 checker 全在提交之前完成。"""
    import onnx
    axes = {}
    for name in module.input_names:
        axes[name] = {0: 'batch'}
        if example[name].ndim > 1:
            axes[name][1 if name != 'vocoder_noise' else 2] = (
                'tokens' if name == 'tokens' else 'frames')
    for name in outputs:
        axes[name] = {0: 'batch', 1: 'samples' if vocoder or name == 'waveform'
                      else 'tokens' if token_only or name == 'durations' else 'frames'}
    with _cummax_symbolic(), warnings.catch_warnings():
        warnings.simplefilter('ignore', torch.jit.TracerWarning)
        torch.onnx.export(module, tuple(example[name] for name in module.input_names), str(path),
            input_names=list(module.input_names), output_names=list(outputs), dynamic_axes=axes,
            opset_version=OPSET, dynamo=False, external_data=False,
            do_constant_folding=True, custom_opsets={'chaos_export': 1})
    graph = onnx.load(str(path), load_external_data=True)
    _replace_cummax(graph)
    _sanitize_graph(graph, set(module.input_names) | set(outputs))
    if getattr(module, 'registration_control_revision', None) == 2:
        # 图内版本标记与实际字段/宿主合同一起校验，禁止只换manifest冒充新能力。
        graph.metadata_props.add(key='chaosinger.registration_control_revision', value='2')
    if getattr(module, 'acoustic_identity_revision', 0) in (1, 2):
        # 仅保留由代码生成的数值协议标记，不携带训练路径或歌手名称。
        # TLX据此核对全部投影是否被适配，包括零初始化导致的CSE合并。
        graph.model_version = 3
        graph.metadata_props.add(key='chaosinger.acoustic_identity_revision',
                                 value=str(module.acoustic_identity_revision))
        graph.metadata_props.add(key='chaosinger.acoustic_identity_flow', value=str(int(module.use_flow)))
        if module.acoustic_identity_revision == 2:
            graph.metadata_props.add(key='chaosinger.acoustic_identity_norm', value='bounded_post_rms_film_v1')
            graph.metadata_props.add(key='chaosinger.acoustic_identity_layers', value=str(module.identity_film_layers))
    _save_onnx_graph(graph, path, external_weights=external_weights)
    onnx.checker.check_model(str(path), full_check=True)
    return graph


def _verify_graph(module, path: Path, examples, outputs):
    """真实 ORT CPU 执行与同权重 Torch 对照；不靠形状标注声称动态支持。"""
    import onnxruntime as ort
    # 固定真实样例数，生成器也只消费一次；会话初始化本身不计作已验证样例。
    examples = tuple(examples)
    with Progress(len(examples), desc='ORT 多尺寸验证', unit='例', position=1,
                  stream=sys.stderr) as progress:
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=settings, providers=['CPUExecutionProvider'])
        checks = []
        for values in examples:
            arguments = tuple(values[name] for name in module.input_names)
            with torch.inference_mode():
                expected = module(*arguments)
            if isinstance(expected, torch.Tensor):
                expected = (expected,)
            feed = {item.name: values[item.name].detach().cpu().numpy() for item in session.get_inputs()}
            actual = session.run(list(outputs), feed)
            maximum = 0.
            for name, reference, observed in zip(outputs, expected, actual, strict=True):
                reference = reference.detach().cpu().numpy()
                if reference.shape != observed.shape or not np.isfinite(observed).all():
                    raise RuntimeError(f'ONNX {name} 动态形状或有限值验收失败')
                if reference.dtype == np.bool_:
                    np.testing.assert_array_equal(observed, reference)
                else:
                    np.testing.assert_allclose(observed, reference, atol=2e-4, rtol=2e-4,
                                               err_msg=f'ONNX {name} 与原推理不一致')
                    maximum = max(maximum, float(np.max(np.abs(observed - reference), initial=0)))
            check = {'batch': int(arguments[0].shape[0]), 'max_absolute_error': maximum}
            if 'tokens' in values:
                check['tokens'] = int(values['tokens'].shape[1])
            if 'frame_mask' in values:
                check['frames'] = int(values['frame_mask'].shape[1])
            elif 'mel' in values:
                check['frames'] = int(values['mel'].shape[1])
            checks.append(check)
            progress.advance(**check)
    return {'provider': 'CPUExecutionProvider', 'cases': checks, 'passed': True}


def _speaker_id(freeze_spk, table):
    if freeze_spk is None:
        return None
    if type(freeze_spk) is int:
        index = freeze_spk
    elif isinstance(freeze_spk, str) and freeze_spk in table:
        index = table[freeze_spk]
    elif isinstance(freeze_spk, str) and re.fullmatch(r'\d+', freeze_spk):
        index = int(freeze_spk)
    else:
        raise ValueError('freeze_spk 仅支持单一现有歌手键或整数 ID，不支持混合语法')
    if not 0 <= index < len(table):
        raise ValueError('freeze_spk 不在实际 embedding 路由范围')
    return index


def _public_tables(payload):
    """语言与音素可以公开；内部歌手键永不照搬，数值路由保持原值。"""
    languages = payload['languages']
    if any(not re.fullmatch(r'[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*', name) for name in languages):
        raise ValueError('语言键不是公开语言代码，不能直接发布内部命名空间')
    vocabulary = payload['vocabulary']
    for name in vocabulary:
        if name == '<pad>':
            continue
        language, separator, phone = name.partition(':')
        if (not separator or language not in languages or not phone
                or any(x in phone for x in ('/', '\\', '\x00', '\n', '\r', ':'))):
            raise ValueError('词表不满足公开 language:phoneme 规范')
    return {'vocabulary': vocabulary, 'languages': languages,
            'speakers': {f'voice_{index:04d}': index for index in range(len(payload['speakers']))}}



def export_onnx(checkpoint_path: str, output_dir: str, *, include_vocoder: bool = False,
                steps: int | None = None, export_spk=None, freeze_spk=None,
                expected_step: int | None = None, emb_names=None, vocoder_out=None,
                expose_source_filter=False, acoustic_reference=None) -> dict[str, Any]:
    """从唯一训练模型导出 model.onnx，所有身份选择均作用于实际 embedding。

    默认图共同输出时长、音高、声学与控制；随包声码器也内联至同一张图。
    发布时只修改独立部署副本，不改原 checkpoint、训练配置或优化器。
    """
    if vocoder_out is not None:
        if acoustic_reference is not None:
            raise ValueError('载波条件桥仅用于VAR，不能套用ACO/声码器导出')
        if include_vocoder or expose_source_filter:
            raise ValueError('独立vocoder_out不能同时要求内联声码器或内部导出开关')
        from deployment.vocoder import export_acoustic_with_vocoder
        return export_acoustic_with_vocoder(checkpoint_path, output_dir, vocoder_out,
            steps=steps, export_spk=export_spk, freeze_spk=freeze_spk,
            expected_step=expected_step, emb_names=emb_names)
    if type(include_vocoder) is not bool:
        raise ValueError('include_vocoder 必须为布尔值')
    if expected_step is not None and (type(expected_step) is not int or expected_step < 0):
        raise ValueError('expected_step 必须是非负整数或 None，不能为布尔值')
    if steps is not None and (type(steps) is not int or not 1 <= steps <= 64):
        raise ValueError('ONNX 固定积分步数 steps 必须为 1..64 的整数')
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as error:
        raise RuntimeError('真实 ONNX 导出和验收需要现有环境安装 onnx、onnxruntime') from error
    from inference.native import read_inference_checkpoint
    from deployment.speakers import build_speaker_export
    from deployment.assets import embedding_files
    # 总量只计实际工作阶段；未请求声码器时不虚增一次“跳过完成”。
    # 上下文覆盖 checkpoint 到原子发布全过程，异常及 Ctrl+C 都会关闭进度。
    with Progress(5 + int(include_vocoder), desc='checkpoint 加载与身份配置',
                  unit='阶段', stream=sys.stderr) as progress:
        payload = read_inference_checkpoint(checkpoint_path)
        if expected_step is not None and payload['step'] != expected_step:
            raise ValueError('checkpoint 载荷步数与显式 --ckpt 选择不一致，拒绝导出其它步数')
        config = payload['resolved_config']
        if acoustic_reference is not None and (config.task != 'variance'
                or config.model.variance_vibrato_revision != 1
                or config.model.variance_vibrato_condition_revision != 1):
            raise ValueError('显式ACO载波条件桥要求新版颤音VAR及条件版本1')
        if expose_source_filter and (config.task != 'acoustic' or config.model.source_filter_revision != 2):
            raise ValueError('独立声码器接线要求Acoustic声门revision2')
        if config.task == 'variance' and (include_vocoder or steps is not None):
            raise ValueError('Variance 发布时不接入声码器或 Reflow 步数')
        tables = _public_tables(payload)
        selected_steps = config.model.flow_steps if steps is None else steps
        if not 1 <= selected_steps <= 64:
            raise ValueError('ONNX 固定 flow 积分步数超出已支持范围 1..64')
        use_flow = config.task != 'variance' and config.loss.flow > 0 and payload['step'] > config.loss.flow_start_step
        if steps is not None and not use_flow:
            raise ValueError('此 checkpoint 尚未启用/训练 flow，不能用 steps 激活随机流')
        output = project_path(output_dir, output=True)
        if output == PROJECT_ROOT or output.exists():
            raise FileExistsError('ONNX 输出必须是尚不存在的项目内目录')
        progress.advance()
        progress.set_description('模型准备与声线配置')
        # 只读导出不能扰动训练 RNG；部署模型从严格加载的同一组权重构造。
        with torch.random.fork_rng(devices=[]):
            if config.task == 'unified':
                model_type = NeuralSinger
            else:
                from modules.neural.split import AcousticSinger, VarianceSinger
                model_type = VarianceSinger if config.task == 'variance' else AcousticSinger
            model = model_type(config, len(payload['vocabulary']), len(payload['speakers']), len(payload['languages'])).cpu().eval()
        weights = payload.get('ema') or payload['model']
        reference = model.state_dict()
        if set(weights) != set(reference):
            raise ValueError('checkpoint 模型权重名称不完整或包含额外权重')
        for name, value in weights.items():
            if (value.dtype != reference[name].dtype or value.shape != reference[name].shape
                    or value.layout != reference[name].layout or not torch.isfinite(value).all()):
                raise ValueError('checkpoint 权重形状、类型或有限值不匹配')
        model.load_state_dict(weights, strict=True)
        # 底模是完整训练说话人的等权身份。必须在产品选线/混合/冻结之前保留
        # 原表，不能把单声线库或Myun四条公开声线的子集均值当成全体训练底模。
        population_embeddings = model.speaker.weight.detach().clone() if config.task in ('variance', 'acoustic') else None
        selection = build_speaker_export(payload['speakers'], model.speaker.weight,
                                         export_spk=export_spk, freeze_spk=freeze_spk)
        selected_files = embedding_files(selection.speakers, emb_names)
        # 选择/混合后的部署表是真正的输入路由，未选声线不留在图中；不只改 JSON。
        with torch.random.fork_rng(devices=[]):
            model.speaker = nn.Embedding.from_pretrained(selection.embeddings.detach().clone(), freeze=True)
        frozen = selection.frozen_id
        examples = [_example(model, b, t, n, seed) for b, t, n, seed in (
            (1, 37, 4, 19), (2, 57, 5, 20), (1, 73, 3, 21), (1, 1, 1, 22))]
        from deployment.split_onnx import prepare_examples
        prepare_examples(model, examples)
        if frozen is not None:
            for item in examples:
                item['speaker_id'].fill_(frozen)
        progress.advance()
        output.parent.mkdir(parents=True, exist_ok=True)
        stage = output.with_name(f'.{output.name}.{uuid.uuid4().hex}.staging')
        stage.mkdir()
        try:
            vocoder_module = None
            if include_vocoder:
                progress.set_description('可选 vocoder 准备')
                from modules.vocoders.pc_nsf import PCNSFHiFiGAN
                from utils.audio import AudioSpec
                source = project_path(payload['resolved_path'])
                from deployment.native import verify_bundle
                bundle = verify_bundle(source)
                checkpoint = ((source.parent / bundle['vocoder']).resolve()
                              if bundle and bundle.get('vocoder') else project_path(config.vocoder_checkpoint))
                with torch.random.fork_rng(devices=[]):
                    vocoder = PCNSFHiFiGAN(checkpoint, AudioSpec(**config.audio), device='cpu')
                vocoder_module = _VocoderGraph(vocoder.generator).eval()
                if vocoder_module.has_noise:
                    for item in examples:
                        item['vocoder_noise'] = torch.zeros(item['tokens'].shape[0],
                            vocoder.generator.conv_pre.out_channels, item['mel2ph'].shape[1])
                progress.advance()
            progress.set_description('ONNX 生成 / sanitize / checker')
            if config.task == 'unified':
                graph = _UnifiedGraph(model, selected_steps, use_flow, frozen, vocoder_module).eval()
            else:
                from deployment.split_onnx import AcousticGraph, VarianceGraph
                graph = (VarianceGraph(model, frozen) if config.task == 'variance'
                         else AcousticGraph(model, selected_steps, use_flow, frozen, vocoder_module,
                                            expose_source_filter=expose_source_filter)).eval()
            # 声学网络、Reflow、可选 PC-NSF 和全部数值权重均写入这一个模型。
            _export_graph(graph, stage / 'model.onnx', examples[0], graph.output_names,
                          external_weights=False)
            # 导图、脱敏和 checker 均成功才算完成一个阶段，耗时不代表图内百分比。
            progress.advance()
            progress.set_description('ORT 多尺寸验证')
            validation = _verify_graph(graph, stage / 'model.onnx', examples, graph.output_names)
            progress.advance()
            progress.set_description('emb 与 manifest 完整发布')
            # .emb 保存 float32 原始向量；名称为产品 ID/显式别名，
            # 图内部仍包含相同的数值路由，不需要加载训练 checkpoint 或来源映射。
            embedding_files = {}
            for name, index in selection.speakers.items():
                file = stage / selected_files[name]
                vector = selection.embeddings[index].detach().cpu().numpy().astype('<f4', copy=False)
                file.write_bytes(vector.tobytes())
                if not np.array_equal(np.fromfile(file, dtype='<f4'), vector):
                    raise RuntimeError('声线 embedding 文件回读不一致')
                embedding_files[name] = file.name
            # 原PT也从其完整EMA表计算平均身份；不增加可训练参数，不要求额外
            # 端点曝光。资产合同明确标记等权平均，绝不冒充历史学习型中立身份。
            from deployment.speaker_base import export_speaker_base
            base_contract = export_speaker_base(model, payload, stage,
                population_embeddings=population_embeddings)
            # 公开模型不是项目源码分发，不再复制源码树的 LICENSE 冒充模型许可。
            manifest = {'schema_version': 2, 'format': 'onnx', 'model_version': '2',
                'interface': 'chaosinger.v2.onnx.v3', 'model': 'model.onnx',
                'graphs': {'model': 'model.onnx'}, 'audio': dict(config.audio), 'opset': OPSET,
                'vocabulary': tables['vocabulary'], 'languages': tables['languages'],
                'speakers': selection.speakers, 'speaker_mode': selection.mode,
                'speaker_embeddings': {'files': embedding_files, 'dtype': 'float32_little_endian',
                                       'dimension': int(selection.embeddings.shape[1])},
                'frozen_speaker_id': frozen, 'includes_vocoder': include_vocoder,
                'flow_steps': selected_steps if use_flow else 0,
                'noise': 'external_standard_normal_B_T_M' if use_flow else None,
                'inputs': list(graph.input_names), 'outputs': list(graph.output_names),
                'controls': {'continuous': [dict(name=s.name, lower=s.lower, upper=s.upper, unit=s.unit)
                                             for s in CONTINUOUS],
                             'encoding': 'continuous_normalized_minus_one_to_one_with_mask',
                             'categorical': {'onset': CATEGORIES['onset']},
                             'registry_hash': registry_hash(config.model.registration_control_revision),
                             'semantics': CONTROL_SEMANTICS},
                'input_contract': {'time_axis': 'frame_start', 'tokens': 'int64_B_N; pad=0',
                    'mel2ph': 'int64_B_T; 1_based_token_index; padding=0',
                    'frame_mask': 'bool_B_T; at_least_one_valid_frame_per_row',
                    'note_midi': 'float32_B_T_MIDI_semitones', 'note_rest': 'bool_B_T',
                    'note_phase': 'float32_B_T_in_0_1', 'phone_phase': 'float32_B_T_in_0_1',
                    'note_duration': 'float32_B_T_seconds', 'language_id': 'int64_B',
                    'speaker_id': 'int64_B_exported_embedding_row; absent_when_frozen',
                    'overrides': 'controls/control_mask float32_B_T_12; registration_strengths/registration_mask float32_B_T_4; onset int64_B_T; onset_mask float32_B_T',
                    'durations': 'float32_B_N_positive_frame_proportions; caller_times_take_precedence',
                    'waveform': 'optional_float32_B_samples; samples=frames*hop_size',
                    'host_validation_required': True},
                'validation': validation,
                'files': {p.name: sha256_file(p) for p in stage.iterdir() if p.is_file()}}
            registration_revision = config.model.registration_control_revision
            manifest['controls']['registration_control'] = registration_control()
            if base_contract is not None:
                manifest['speaker_base'] = base_contract
            if config.task != 'unified':
                from basics.controls import STATE_DIM
                manifest['task'] = config.task
                manifest['interface'] = f'chaosinger.v2.onnx.{config.task}.v4'
                manifest['graphs'] = {config.task: 'model.onnx'}
                contract = manifest['input_contract']
                contract['condition_state'] = f'float32_B_T_{STATE_DIM}; continuous +/-1; independent registration strengths[12:16]; onset simplex[16:19]'
                if config.task == 'acoustic':
                    contract.pop('overrides')
                    contract.pop('durations')
                    contract['condition_f0'] = 'float32_B_T_Hz; 0 on unvoiced and padding'
                    contract['condition_voiced'] = 'bool_B_T; external voicing condition'
                    manifest['reflow_t0'] = config.model.reflow_t0 if use_flow else None
                    if include_vocoder or expose_source_filter:
                        manifest['source_filter_revision'] = config.model.source_filter_revision
                        if config.model.source_filter_revision == 2:
                            # 版本 2 的激励补充复用 PCNSF 内部相位，并在原注入点
                            # 形成有界残差；只声明内联职责，不增加独立 source 输入。
                            manifest['source_filter_role'] = 'bounded_pcnsf_excitation_residual'
                            manifest['source_phase_clock'] = 'pcnsf_internal_linear_f0_v1'
                    if expose_source_filter:
                        contract['source_filter'] = 'float32_B_T_8_predicted_excitation_parameters'
                    revision = getattr(config.model, 'acoustic_identity_revision', 0)
                    manifest['acoustic_identity_revision'] = revision
                    if revision in (1, 2):
                        manifest['speaker_embeddings']['shared_injections'] = (
                            ['encoder', 'acoustic'] + (['phonator_film'] if revision == 2 else [])
                            + (['flow'] if use_flow else []))
                        if revision == 2:
                            manifest['identity_normalization'] = {
                                'kind': 'bounded_post_rms_film_v1', 'layers': config.model.phonator_layers,
                                'scale': .25, 'embedding': 'same_speaker_table'}
                    from deployment.speakers import validate_acoustic_identity_manifest
                    validate_acoustic_identity_manifest(manifest)
                else:
                    from basics.vocal_outputs import VARIANCE_INTERFACE, vocal_output_contract
                    manifest['interface'] = VARIANCE_INTERFACE
                    manifest['vocal_outputs'] = vocal_output_contract(registration_revision)
                    contract['vocal_parameters'] = 'named float32_B_T outputs; units and state indices in vocal_outputs'
                    manifest['controls']['registration_control'] = registration_control(registration_revision)
                    contract['overrides'] = ('controls/control_mask float32_B_T_12; '
                        'registration_strengths/registration_mask float32_B_T_4; onset int64_B_T; onset_mask float32_B_T')
                    contract.pop('waveform')
                    contract['periodicity_proxy'] = 'float32_B_T; uncalibrated acoustic periodicity proxy'
                    manifest['voicing_threshold'] = config.model.voicing_threshold
            if config.task != 'unified':
                if acoustic_reference is not None:
                    from deployment.variance_carrier import build_carrier_contract
                    manifest['acoustic_conditioning'] = build_carrier_contract(manifest, acoustic_reference)
                from deployment.voicebank_config import write_voicebank_config, verify_voicebank_config
                write_voicebank_config(stage, manifest)
                verify_voicebank_config(stage, manifest)
            (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
                                                          allow_nan=False) + '\n', encoding='utf-8')
            os.replace(stage, output)
            # 只有目录原子提交成功后才显示已发布，写文件失败/中断均保持未完成。
            progress.set_description('ONNX 已发布')
            progress.advance()
            return manifest
        finally:
            if stage.exists():
                if stage.parent != output.parent or not stage.resolve().is_relative_to(PROJECT_ROOT):
                    raise RuntimeError('ONNX 临时目录安全检查失败')
                shutil.rmtree(stage)
