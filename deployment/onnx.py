"""纯 v3 ONNX 导出与数值验真；正式档严格384d，小结构仅内部单元测试。

图内不复制物理归一化、不使用随机算子，也不把静态轴声明当成动态验收。
正式三图默认内联单文件；显式侧车与超阈值权重仍按路径 checker 并逐文件验签。
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import shutil
import threading
from uuid import uuid4
import warnings

import numpy as np
import torch

from basics.contract import (CONTRACT_BUFFER, STATE_DIM, STATE_FIELDS, STATE_INDEX,
                            contract, contract_hash, encode_state, neutral_state_values)
from basics.phonemes import vocabulary_size
from deployment.assets import embedding_files as resolve_embedding_files
from deployment.speaker_base import export_speaker_base
from deployment.speakers import build_speaker_export, validate_deployment_tables
from deployment.contracts import (INTERFACE, ROOT, relative_path, canonical_hash,
    sha256_file, validate_external_data, validate_manifest, verify_files)
from deployment.split_onnx import AcousticGraph, BATCH_FIELDS, VarianceGraph, VocoderGraph

OPSET = 18
_EXPORT_LOCK = threading.RLock()
# 保留大权重的通用序列化能力；384d默认低于此阈值，不生成外部权重侧车。
EXTERNAL_THRESHOLD = 1_800_000_000
PRODUCTION_STRUCTURE = {'hidden_size': 384, 'num_heads': 6, 'ffn_multiplier': 4,
    'encoder_layers': 6, 'state_layers': 3, 'phonator_layers': 12,
    'flow_layers': 6, 'kernel_size': 15, 'flow_steps': 8}
# 固定500个唯一音素ID、20歌手、3语言时的结构门禁，非任意声库表规模的计数。
PRODUCTION_BENCHMARK_COUNTS = {'variance': 124831949, 'acoustic': 129226648}


def require_production_model(model):
    """核对唯一硬结构，记录真实计数；全层独立、全部FFN=4，不按旧估算缩容。"""
    m = model.config.model
    wrong = {name: getattr(m, name, None) for name, expected in PRODUCTION_STRUCTURE.items()
             if getattr(m, name, None) != expected}
    if wrong:
        raise ValueError(f'正式v3-flash仅允许唯一384d结构，实际不符：{wrong}')
    count = sum(parameter.numel() for parameter in model.parameters())
    named = list(model.named_parameters(remove_duplicate=False))
    if len(named) != len(list(model.named_parameters())):
        raise ValueError('正式v3要求全部层独立，拒绝共享参数别名')
    return count


@contextmanager
def _symbolics():
    """TorchScript缺失算子只做精确标准ONNX展开；不改变训练模型实现。"""
    from torch.onnx import symbolic_helper
    from torch.onnx._internal.torchscript_exporter.registration import registry

    @symbolic_helper.parse_args('v', 'i')
    def cummax(graph, value, axis):
        if axis != 1 or symbolic_helper._get_tensor_rank(value) != 2 or value.type().scalarType() != 'Long':
            raise NotImplementedError('只支持时间轴二维int64 cummax')
        first, second = graph.op('chaos_export::Cummax', value, outputs=2)
        first.setType(value.type())
        second.setType(value.type())
        return first, second

    def expm1(graph, value):
        return graph.op('Sub', graph.op('Exp', value),
                        graph.op('Constant', value_t=torch.tensor(1., dtype=torch.float32)))

    def exp2(graph, value):
        dtype = torch.float64 if value.type().scalarType() == 'Double' else torch.float32
        return graph.op('Pow', graph.op('Constant', value_t=torch.tensor(2., dtype=dtype)), value)

    functions = {'aten::cummax': cummax, 'aten::expm1': expm1, 'aten::exp2': exp2}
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


def _replace_cummax(model):
    """O(T) Scan保持相等最大值取最后下标；避免构造T×T的大句长矩阵。"""
    from onnx import TensorProto as T, helper as h, numpy_helper
    replacement = []
    for serial, node in enumerate(model.graph.node):
        if node.domain != 'chaos_export':
            replacement.append(node)
            continue
        if node.op_type != 'Cummax' or len(node.output) != 2:
            raise ValueError('未知ONNX中间运算')
        prefix = f'v3_prefix_{serial}_'
        def constant(name, value):
            return h.make_node('Constant', [], [prefix + name],
                               value=numpy_helper.from_array(np.asarray(value)))
        replacement.extend([
            h.make_node('Shape', [node.input[0]], [prefix + 'shape']),
            constant('zero', np.int64(0)), constant('axes', np.array([0], np.int64)),
            h.make_node('Gather', [prefix + 'shape', prefix + 'zero'], [prefix + 'batch']),
            h.make_node('Unsqueeze', [prefix + 'batch', prefix + 'axes'], [prefix + 'batch_shape']),
            h.make_node('ConstantOfShape', [prefix + 'batch_shape'], [prefix + 'max_init'],
                value=numpy_helper.from_array(np.array([np.iinfo(np.int64).min], np.int64))),
            h.make_node('ConstantOfShape', [prefix + 'batch_shape'], [prefix + 'index_init'],
                value=numpy_helper.from_array(np.array([0], np.int64)))])
        body = h.make_graph([
            h.make_node('GreaterOrEqual', ['column', 'previous_max'], ['update']),
            h.make_node('Where', ['update', 'column', 'previous_max'], ['next_max']),
            h.make_node('Where', ['update', 'step', 'previous_index'], ['next_index']),
            h.make_node('Constant', [], ['one'], value=numpy_helper.from_array(np.array(1, np.int64))),
            h.make_node('Add', ['step', 'one'], ['next_step']),
            h.make_node('Identity', ['next_max'], ['scan_max']),
            h.make_node('Identity', ['next_index'], ['scan_index'])], 'v3_prefix_max',
            [h.make_tensor_value_info(name, T.INT64, [] if name == 'step' else ['batch'])
             for name in ('previous_max', 'previous_index', 'step', 'column')],
            [h.make_tensor_value_info(name, T.INT64, [] if name == 'next_step' else ['batch'])
             for name in ('next_max', 'next_index', 'next_step', 'scan_max', 'scan_index')])
        replacement.append(h.make_node('Scan',
            [prefix + 'max_init', prefix + 'index_init', prefix + 'zero', node.input[0]],
            [prefix + 'final_max', prefix + 'final_index', prefix + 'final_step', *node.output],
            body=body, num_scan_inputs=1, scan_input_axes=[1], scan_output_axes=[1, 1]))
    del model.graph.node[:]
    model.graph.node.extend(replacement)
    retained = [entry for entry in model.opset_import if entry.domain != 'chaos_export']
    del model.opset_import[:]
    model.opset_import.extend(retained)


def _example(model, *, batch_size=1, frames=9, tokens=3, seed=19):
    """使用同一32维物理编码构造可复现有效条件，并覆盖清音、休止及不同padding。"""
    rng = torch.Generator().manual_seed(seed)
    batch, count = batch_size, min(tokens, model.phone.num_embeddings - 1)
    index = (torch.arange(frames) * count // frames + 1)[None].expand(batch, -1).clone()
    mask = torch.arange(frames)[None] < (frames - torch.arange(batch).clamp_max(max(frames - 1, 0)))[:, None]
    rests = (torch.arange(frames)[None].expand(batch, -1) % 5 == 1) & mask
    phase = torch.arange(frames).float()[None].expand(batch, -1) / max(frames, 1)
    values = {'tokens': torch.arange(1, count + 1)[None].expand(batch, -1).clone(),
        'speaker_id': torch.arange(batch) % model.speaker.num_embeddings,
        'language_id': torch.arange(batch) % model.language.num_embeddings,
        'speaker_strength': torch.linspace(.3, 1., batch),
        'duration_score': torch.tensor([1., 1., .24, 64., 0.]).expand(batch, count, -1).clone(),
        'token_note_midi': torch.full((batch, count), 60.),
        'token_note_rest': torch.zeros(batch, count, dtype=torch.bool),
        'mel2ph': index * mask, 'frame_mask': mask,
        'note_midi': torch.full((batch, frames), 60.), 'note_rest': rests,
        'note_phase': phase, 'phone_phase': phase,
        'note_duration': torch.full((batch, frames), frames * model.config.audio['hop_size'] / model.config.audio['sample_rate'])}
    physical = {field.name: torch.full((batch, frames), field.neutral) for field in STATE_FIELDS}
    physical.update(f0=torch.where(~rests & mask, 233., 0.), voiced=(~rests & mask).float())
    encoded = encode_state(physical, mask)
    values.update(state=encoded.clone(), state_mask=torch.zeros_like(encoded),
        condition_state=encoded, condition_f0=physical['f0'], condition_voiced=~rests & mask,
        noise=torch.randn(batch, frames, model.config.audio['num_mels'], generator=rng))
    # 强制可见有声帧，避免随机头全清音造成“输出恒零”式的无效等价验收。
    values['state_mask'][..., STATE_INDEX['voiced']] = mask
    values['state_mask'][..., STATE_INDEX['vibrato_rate_hz']] = mask
    return values


def _vocoder_example(graph, audio, *, batch_size=1, frames=7, seed=51):
    rng = torch.Generator().manual_seed(seed)
    mask = torch.arange(frames)[None] < (frames - torch.arange(batch_size).clamp_max(max(0, frames - 1)))[:, None]
    voiced = mask & (torch.arange(frames)[None] % 4 != 1)
    # 微观头测试必须非零，否则残差和周期门参数可能被常量折叠后掩盖问题。
    return {'mel': torch.randn(batch_size, frames, audio['num_mels'], generator=rng) * .3 - 4.,
        'f0': torch.where(voiced, 180. + torch.arange(frames).float()[None] * 3., 0.),
        'voiced': voiced, 'frame_mask': mask,
        'source_filter': torch.randn(batch_size, frames, 12, generator=rng) * .4,
        'vocoder_noise': torch.randn(batch_size, 1, frames * graph.vocoder.generator.upp, generator=rng)}


def _dynamic_axes(module, example):
    axes = {}
    token_fields = {'tokens', 'token_note_midi', 'token_note_rest', 'duration_score'}
    for name in module.input_names:
        axes[name] = {0: 'batch'}
        if example[name].ndim > 1:
            axis = 2 if name == 'vocoder_noise' else 1
            axes[name][axis] = ('source_samples' if name == 'vocoder_noise'
                                else 'tokens' if name in token_fields else 'frames')
    for name in module.output_names:
        axes[name] = {0: 'batch', 1: ('samples' if name == 'waveform'
                          else 'tokens' if name == 'durations' else 'frames')}
    return axes


def _export_graph(module, path, example, *, external_weights=False, tables=None):
    """从真实权重导出。checker只接受文件路径，从而支持超过2GiB的权重载荷。"""
    import onnx
    path = Path(path)
    parameter_bytes = sum(value.numel() * value.element_size() for value in module.state_dict().values())
    external = external_weights or parameter_bytes >= EXTERNAL_THRESHOLD
    module.eval()
    if any(parameter.device.type != 'cpu' for parameter in module.parameters()):
        raise ValueError('序列化统一使用CPU模型；GPU门禁另行协调，禁止隐式迁移占用显存')
    path.parent.mkdir(parents=True, exist_ok=True)
    with _symbolics(), warnings.catch_warnings():
        warnings.simplefilter('ignore', torch.jit.TracerWarning)
        torch.onnx.export(module, tuple(example[name] for name in module.input_names), str(path),
            input_names=list(module.input_names), output_names=list(module.output_names),
            dynamic_axes=_dynamic_axes(module, example), opset_version=OPSET,
            dynamo=False, external_data=external, do_constant_folding=True,
            custom_opsets={'chaos_export': 1})
    # 外部权重不读回RAM，不调用SerializeToString或ByteSize造成二次2GiB溢出。
    graph = onnx.load(str(path), load_external_data=False)
    _replace_cummax(graph)
    _lower_boolean_tiles(graph)
    _name_graph_nodes(graph)
    graph.model_version = 3
    graph.doc_string = ''
    del graph.metadata_props[:]
    for key, value in {'chaosinger.interface': INTERFACE, 'chaosinger.contract_revision': '3',
            'chaosinger.state_contract_sha256': contract_hash(),
            'chaosinger.source_filter_revision': '3'}.items():
        graph.metadata_props.add(key=key, value=value)
    if hasattr(module, 'performance_sha256'):
        graph.metadata_props.add(key='chaosinger.performance_sha256', value=module.performance_sha256)
    if tables is not None:
        # 在序列化真实图时绑定音素/身份表，禁止事后仅重写 JSON 给旧图补签。
        for key, value in {'tables_sha256': canonical_hash(tables),
                'vocab_size': str(tables['vocab_size']),
                'global_phonemes': json.dumps(tables['global_phonemes'], ensure_ascii=False),
                'merged_phoneme_groups': json.dumps(tables['merged_phoneme_groups'], ensure_ascii=False)}.items():
            graph.metadata_props.add(key='chaosinger.' + key, value=value)
    if external:
        # 小fixture同样能强制此路径，验证侧车文件、SHA和ORT加载，而非仅测试if分支。
        onnx.save_model(graph, str(path), save_as_external_data=True,
            all_tensors_to_one_file=True, location=path.name + '.data', size_threshold=1024)
    else:
        onnx.save_model(graph, str(path))
    files = {file.relative_to(path.parent).as_posix(): sha256_file(file)
             for file in path.parent.rglob('*') if file.is_file()}
    validate_external_data(path.parent, graph, files)
    onnx.checker.check_model(str(path), full_check=True)
    for value in (*graph.graph.input, *graph.graph.output):
        shape = value.type.tensor_type.shape.dim
        if len(shape) < 1 or not shape[0].dim_param:
            raise RuntimeError(f'{value.name}缺少动态batch轴')
        if len(shape) > 1 and value.name not in ('speaker_id', 'language_id', 'speaker_strength'):
            axis = 2 if value.name == 'vocoder_noise' else 1
            if not shape[axis].dim_param:
                raise RuntimeError(f'{value.name}缺少动态时间轴')
    return {'inputs': [value.name for value in graph.graph.input],
            'outputs': [value.name for value in graph.graph.output],
            'external_data': sorted(validate_external_data(path.parent, graph, files)),
            'parameter_bytes': parameter_bytes}


def _name_graph_nodes(model):
    """标准Scan辅助节点也保留唯一名字，profile可准确关联原图的数据来源证明。"""
    def visit(graph, prefix):
        for index, node in enumerate(graph.node):
            if not node.name:
                node.name = f'{prefix}_{index}_{node.op_type}'
            for serial, attribute in enumerate(node.attribute):
                if attribute.HasField('g'):
                    visit(attribute.g, f'{prefix}_{index}_{serial}')
                for child_index, child in enumerate(attribute.graphs):
                    visit(child, f'{prefix}_{index}_{serial}_{child_index}')
    visit(model.graph, 'v3_export')


def _lower_boolean_tiles(model):
    """CUDA EP不实现bool Tile：用精确0/1的float32复制后转回bool，掩码逐位等价。

    只修改明确推导为bool的Tile；浮点模型数据、相位和微观参数一律不改。
    CPU/GPU都必须对同一组序列化参考输出再次验真。
    """
    from onnx import TensorProto as T, helper
    changed = 0
    def visit(graph, outer=None):
        nonlocal changed
        types = {} if outer is None else dict(outer)
        types.update({value.name: value.type.tensor_type.elem_type for value in graph.input})
        types.update({value.name: value.data_type for value in graph.initializer})
        replacement = []
        for index, node in enumerate(graph.node):
            if node.op_type == 'Tile' and types.get(node.input[0]) == T.BOOL:
                prefix = f'v3_bool_tile_{index}'
                original = node.output[0]
                replacement.append(helper.make_node('Cast', [node.input[0]], [prefix + '_float_input'],
                    name=prefix + '_cast_input', to=T.FLOAT))
                node.input[0] = prefix + '_float_input'
                node.output[0] = prefix + '_float_output'
                replacement.append(node)
                replacement.append(helper.make_node('Cast', [prefix + '_float_output'], [original],
                    name=prefix + '_cast_output', to=T.BOOL))
                types[original] = T.BOOL
                changed += 1
                continue
            replacement.append(node)
            if node.op_type == 'Cast':
                dtype = next(attribute.i for attribute in node.attribute if attribute.name == 'to')
            elif node.op_type in ('And','Or','Xor','Not','Equal','Greater','GreaterOrEqual','Less','LessOrEqual','IsNaN'):
                dtype = T.BOOL
            elif node.op_type == 'Constant':
                tensors = [attribute.t for attribute in node.attribute if attribute.HasField('t')]
                dtype = tensors[0].data_type if tensors else None
            elif node.op_type in ('Unsqueeze','Squeeze','Reshape','Expand','Tile','Identity','Slice','Transpose'):
                dtype = types.get(node.input[0])
            else:
                dtype = None
            if dtype is not None:
                types.update({name: dtype for name in node.output})
            for attribute in node.attribute:
                if attribute.HasField('g'):
                    visit(attribute.g, types)
                for child in attribute.graphs:
                    visit(child, types)
        del graph.node[:]
        graph.node.extend(replacement)
    visit(model.graph)
    return changed


def _outputs(module, values):
    with torch.inference_mode():
        result = module(*(values[name] for name in module.input_names))
    return (result,) if isinstance(result, torch.Tensor) else tuple(result)


def _verify_graph(module, path, examples, *, atol=2e-4, rtol=2e-4, save_reference=False):
    """CPU ORT逐输出数值比较，输入既改batch也改帧数/音素数并覆盖T=1。"""
    import onnxruntime as ort
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    settings.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=settings, providers=['CPUExecutionProvider'])
    session.disable_fallback()
    checks, arrays = [], {}
    try:
        for index, values in enumerate(examples):
            reference = _outputs(module, values)
            feed = {value.name: values[value.name].detach().cpu().numpy() for value in session.get_inputs()}
            observed = session.run(list(module.output_names), feed)
            if save_reference:
                arrays.update({f'case{index}/input/{name}': value for name, value in feed.items()})
            errors = {}
            for name, expected, actual in zip(module.output_names, reference, observed, strict=True):
                expected = expected.detach().float().cpu().numpy() if expected.dtype == torch.bfloat16 else expected.detach().cpu().numpy()
                if save_reference:
                    arrays[f'case{index}/output/{name}'] = expected
                if actual.shape != expected.shape or actual.dtype != expected.dtype or not np.isfinite(actual).all():
                    raise RuntimeError(f'{name}动态形状/类型/有限值不一致')
                if actual.dtype.kind in 'biu':
                    np.testing.assert_array_equal(actual, expected, err_msg=name)
                    errors[name] = 0.
                else:
                    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol, err_msg=name)
                    errors[name] = float(np.max(np.abs(actual - expected), initial=0.))
            shape = values['frame_mask'].shape
            checks.append({'batch': shape[0], 'frames': shape[1], 'max_absolute_error': errors})
    finally:
        del session
    if save_reference:
        directory = Path(path).parent
        np.savez_compressed(directory / 'torch_reference.npz', **arrays)
        reference = {'schema_version': 3, 'interface': INTERFACE,
            'graph_sha256': sha256_file(path), 'state_contract_sha256': contract_hash(),
            'arrays': 'torch_reference.npz',
            'arrays_sha256': sha256_file(directory / 'torch_reference.npz'),
            'atol': atol, 'rtol': rtol,
            'cases': [{key: item[key] for key in ('batch', 'frames')} for item in checks]}
        (directory / 'torch_reference.json').write_text(json.dumps(reference,
            ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return {'provider': 'CPUExecutionProvider', 'atol': atol, 'rtol': rtol, 'cases': checks}


def _export_path(value, *, trained):
    """只有已训练模型的正式交付可进入成品目录；验收、临时图仅写工作区。"""
    path = relative_path(value)
    final = ROOT / 'artifacts' / 'export'
    if trained and path != final and path.is_relative_to(final):
        return path
    return relative_path(value, output=True)


def _staging_path(output):
    """先在工作区生成完整声库并验签，失败时成品目录中不出现半成品。"""
    stage = relative_path('work/export_staging/' + uuid4().hex, output=True)
    stage.mkdir(parents=True)
    return stage


def export_model(model, output_dir, *, vocabulary, speakers, languages, task=None,
                 vocoder=None, external_weights=False, unit_fixture=False, training_step=0,
                 vocab_size=None, global_phonemes=None, merged_phoneme_groups=None, dictionary_sha256=None,
                 export_spk=None, freeze_spk=None, emb_names=None, steps=None, vocoder_reference=None,
                 performance=None):
    """可审计单组件导出。unit_fixture只供test调用，正式入口不能启用小模型。"""
    task = task or model.config.task
    if task not in ('variance', 'acoustic', 'vocoder'):
        raise ValueError('只支持VAR/ACO/Vocoder三种v3组件')
    if not unit_fixture:
        require_production_model(model)
    marker = model.state_dict().get(CONTRACT_BUFFER)
    if marker is None or marker.dtype != torch.int64 or marker.ndim != 0 or marker.item() != 3:
        raise ValueError('导出模型必须带真实revision3持久buffer')
    if task == 'vocoder' and any(value is not None for value in (export_spk, freeze_spk, emb_names, steps)):
        raise ValueError('声码器组件不支持 export_spk / freeze_spk / emb_name / steps 选项')
    if steps is not None and (type(steps) is not int or not 1 <= steps <= 64):
        raise ValueError('steps 必须为 1..64 的整数')
    options = {name: value for name, value in (('vocab_size', vocab_size),
        ('global_phonemes', global_phonemes), ('merged_phoneme_groups', merged_phoneme_groups),
        ('dictionary_sha256', dictionary_sha256)) if value is not None}
    source_tables = validate_deployment_tables({'vocabulary': vocabulary, 'speakers': speakers,
                                                'languages': languages, **options})
    if (vocabulary_size(vocabulary) != model.phone.num_embeddings or len(speakers) != model.speaker.num_embeddings
            or len(languages) != model.language.num_embeddings):
        raise ValueError('词表/歌手/语言必须匹配真实模型embedding行数')
    output = _export_path(output_dir, trained=not unit_fixture and training_step > 0)
    if output.exists():
        raise FileExistsError('导出不覆盖已有交付目录，请使用新目录')

    original_speaker = model.speaker
    population_embeddings = None
    selection = None
    selected_files = None
    tables = source_tables
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = _staging_path(output)
    try:
        if task == 'vocoder':
            if vocoder is None:
                raise ValueError('声码器导出需要实际FrozenVocoder')
            graph = VocoderGraph(vocoder, model.wave_source).eval()
            examples = [_vocoder_example(graph, model.config.audio, batch_size=b, frames=t)
                        for b, t in ((1, 7), (2, 11), (1, 1))]
        else:
            population_embeddings = model.speaker.weight.detach().clone()
            selection = build_speaker_export(source_tables['speakers'], population_embeddings,
                                             export_spk=export_spk, freeze_spk=freeze_spk)
            selected_files = resolve_embedding_files(selection.speakers, emb_names)
            tables = validate_deployment_tables({**source_tables, 'speakers': selection.speakers})
            # 导出时用公开选择/混合后的声线替换 speaker 表，并保留全体训练说话人均值作为 0% 底模。
            model.speaker = torch.nn.Embedding.from_pretrained(selection.embeddings.detach().clone(), freeze=True)
            model._exported_speaker_base = (
                population_embeddings.detach().to(device='cpu', dtype=torch.float64).mean(dim=0).to(torch.float32)
            )
            if task == 'variance':
                graph = VarianceGraph(model, frozen_speaker=selection.frozen_id,
                    transition=performance.transition if performance is not None else None).eval()
            else:
                graph = AcousticGraph(model, frozen_speaker=selection.frozen_id, steps=steps,
                                      performance=performance, source_ids=selection.source_ids).eval()
            examples = [_example(model, batch_size=b, frames=t, tokens=n)
                        for b, t, n in ((1, 9, 3), (2, 13, 2), (1, 1, 1))]
        if performance is not None:
            graph.performance_sha256 = performance.sha
            # 默认样本锁定了清浊编辑，另验无手工编辑时实际使用的转音路径。
            if task == 'variance':
                examples[1]['state_mask'].zero_()
        geometry = _export_graph(graph, stage / 'model.onnx', examples[0],
                                 external_weights=external_weights, tables=tables)
        validation = _verify_graph(graph, stage / 'model.onnx', examples, save_reference=True)
        manifest = {'schema_version': 3, 'format': 'onnx', 'interface': INTERFACE,
            'task': task, 'model': 'model.onnx', 'state_contract': contract(),
            'state_contract_sha256': contract_hash(), 'source_filter_revision': 3,
            'opset': OPSET, 'audio': dict(model.config.audio),
            'model_config': vars(model.config.model).copy(),
            'flow_steps': 8 if steps is None else int(steps),
            'max_phrase_seconds': model.config.data['max_phrase_seconds'],
            **tables, 'tables_sha256': canonical_hash(tables),
            'parameter_count': sum(parameter.numel() for parameter in graph.parameters()),
            'production_architecture': not unit_fixture, 'training_step': training_step,
            'validation_scope': 'trained_checkpoint' if training_step > 0 else 'random_structure_engineering_only',
            'validation': {'cpu': validation, 'cuda': None}, **geometry,
            'files': {path.relative_to(stage).as_posix(): sha256_file(path)
                      for path in stage.rglob('*') if path.is_file()}}
        if task in ('variance', 'acoustic'):
            if performance is not None:
                manifest['performance_sha256'] = performance.sha
                if task == 'acoustic':
                    manifest.update(decoder='residual_rotation', residual_scale=performance.scale)
            # 对齐 v2 声库资产：写出每个公开声线的 float32 .emb 与全训练群体均值 base.emb。
            written_embs = {}
            for name, index in selection.speakers.items():
                file = stage / selected_files[name]
                vector = selection.embeddings[index].detach().cpu().numpy().astype('<f4', copy=False)
                file.write_bytes(vector.tobytes())
                if not np.array_equal(np.fromfile(file, dtype='<f4'), vector):
                    raise RuntimeError('声线 embedding 文件回读不一致')
                written_embs[name] = file.name
            base_contract = export_speaker_base(population_embeddings, source_tables['speakers'], stage)
            manifest.update(
                speaker_mode=selection.mode,
                frozen_speaker_id=selection.frozen_id,
                speaker_embeddings={
                    'files': written_embs,
                    'dtype': 'float32_little_endian',
                    'dimension': int(selection.embeddings.shape[1]),
                },
                speaker_base=base_contract,
            )
            manifest['files'].update({
                filename: sha256_file(stage / filename)
                for filename in (*written_embs.values(), base_contract['file'])
            })
            if task == 'acoustic' and vocoder_reference is not None:
                manifest['vocoder'] = dict(vocoder_reference)
        else:
            manifest.update(source_upp=int(vocoder.generator.upp),
                            source_sample_rate=float(vocoder.generator.source_sr))
            source = relative_path(model.config.vocoder_checkpoint)
            notices = {name: source.with_name(name).read_bytes()
                       for name in ('NOTICE.txt', 'NOTICE.zh-CN.txt') if source.with_name(name).is_file()}
            if not notices:
                raise ValueError('实际PC-NSF依赖缺少原始署名声明，拒绝发布不完整声码器包')
            from deployment.assets import vocoder_license_bytes
            (stage / 'LICENSE').write_bytes(vocoder_license_bytes(notices))
        from deployment.voicebank_config import write_voicebank_config
        write_voicebank_config(stage, manifest)
        manifest['files'] = {path.relative_to(stage).as_posix(): sha256_file(path)
                            for path in stage.rglob('*') if path.is_file()}
        validate_manifest(manifest, task)
        verify_files(stage, manifest)
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False,
            indent=2, allow_nan=False) + '\n', encoding='utf-8')
        # 完整checker+ORT+SHA通过后才出现最终目录，不留下半套声库。
        os.rename(stage, output)
        return manifest
    finally:
        model.speaker = original_speaker
        if hasattr(model, '_exported_speaker_base'):
            delattr(model, '_exported_speaker_base')
        if stage.exists():
            shutil.rmtree(stage)


def export_onnx(checkpoint_path, output_dir, *, external_weights=False, validation_only=False,
                export_spk=None, freeze_spk=None, emb_names=None, steps=None,
                vocoder_out=None, vocoder_reference=None):
    """公开正式档导出，只接受v3已完成训练步的checkpoint或显式验收模式。"""
    from inference.native import load_model_checkpoint
    _export_path(output_dir, trained=not validation_only)
    model, payload = load_model_checkpoint(checkpoint_path, allow_untrained=validation_only)
    try:
        if vocoder_out is not None:
            if model.config.task != 'acoustic':
                raise ValueError('仅 Acoustic 检查点支持同时导出独立声码器目录')
            if vocoder_reference is not None:
                raise ValueError('vocoder_out 与 vocoder_reference 不能同时指定')
            vocoder_path = _export_path(vocoder_out, trained=not validation_only)
            output_path = _export_path(output_dir, trained=not validation_only)
            export_vocoder(checkpoint_path, vocoder_out,
                           external_weights=external_weights, validation_only=validation_only)
            relative_vocoder = os.path.relpath(vocoder_path, output_path).replace('\\', '/')
            vocoder_reference = {
                'directory': relative_vocoder,
                'manifest_sha256': sha256_file(vocoder_path / 'manifest.json'),
            }
        from inference.performance_renderer import load_bound_performance
        digest = payload['checkpoint_sha256']
        performance = load_bound_performance(
            digest if model.config.task == 'variance' else None,
            digest if model.config.task == 'acoustic' else None,
            model.config.model.hidden_size, payload['speakers'], 'cpu')
        result = export_model(model, output_dir, vocabulary=payload['vocabulary'], performance=performance,
            speakers=payload['speakers'], languages=payload['languages'],
            external_weights=external_weights, training_step=payload['step'],
            export_spk=export_spk, freeze_spk=freeze_spk, emb_names=emb_names,
            steps=steps, vocoder_reference=vocoder_reference,
            **{key: payload[key] for key in ('vocab_size', 'global_phonemes', 'merged_phoneme_groups', 'dictionary_sha256')})
        return result
    finally:
        del model, payload
        gc.collect()


def export_vocoder(checkpoint_path, output_dir, *, external_weights=False, validation_only=False):
    _export_path(output_dir, trained=not validation_only)
    from inference.native import load_model_checkpoint
    from modules.neural.acoustic_waveform import FrozenVocoder
    from utils.audio import AudioSpec
    model, payload = load_model_checkpoint(checkpoint_path, allow_untrained=validation_only)
    if model.config.task != 'acoustic':
        raise ValueError('声码器导出需要v3 ACO checkpoint')
    vocoder = FrozenVocoder(relative_path(model.config.vocoder_checkpoint), audio_spec=AudioSpec(**model.config.audio))
    return export_model(model, output_dir, task='vocoder', vocoder=vocoder,
        vocabulary=payload['vocabulary'], speakers=payload['speakers'], languages=payload['languages'],
        external_weights=external_weights, training_step=payload['step'],
        **{key: payload[key] for key in ('vocab_size', 'global_phonemes', 'merged_phoneme_groups', 'dictionary_sha256')})


def export_suite(variance_checkpoint, acoustic_checkpoint, output_dir, *, external_weights=False,
                 validation_only=False, export_spk=None, freeze_spk=None, emb_names=None, steps=None):
    """按 v2 声库布局（var/、aco/、vocoder/）一次原子提交完整三图包。"""
    output = _export_path(output_dir, trained=not validation_only)
    if output.exists():
        raise FileExistsError('三图输出需要新目录')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = _staging_path(output)
    base_options = dict(external_weights=external_weights, validation_only=validation_only)
    speaker_options = dict(export_spk=export_spk, freeze_spk=freeze_spk, emb_names=emb_names)
    directories = {'variance': 'var', 'acoustic': 'aco', 'vocoder': 'vocoder'}
    try:
        result = {}
        result['vocoder'] = export_vocoder(acoustic_checkpoint,
            (stage / directories['vocoder']).relative_to(ROOT).as_posix(), **base_options)
        vocoder_reference = {
            'directory': '../' + directories['vocoder'],
            'manifest_sha256': sha256_file(stage / directories['vocoder'] / 'manifest.json'),
        }
        result['variance'] = export_onnx(variance_checkpoint,
            (stage / directories['variance']).relative_to(ROOT).as_posix(),
            **base_options, **speaker_options)
        if result['variance']['task'] != 'variance':
            raise ValueError('VAR/ACO检查点位置或task配对错误')
        result['acoustic'] = export_onnx(acoustic_checkpoint,
            (stage / directories['acoustic']).relative_to(ROOT).as_posix(),
            **base_options, **speaker_options, steps=steps, vocoder_reference=vocoder_reference)
        if result['acoustic']['task'] != 'acoustic':
            raise ValueError('VAR/ACO检查点位置或task配对错误')
        if result['variance'].get('performance_sha256') != result['acoustic'].get('performance_sha256'):
            raise ValueError('导出的 VAR 和 ACO 未配套使用同一演唱层')
        for key in ('audio', 'vocabulary', 'speakers', 'languages', 'vocab_size', 'global_phonemes',
                    'merged_phoneme_groups', 'dictionary_sha256', 'tables_sha256', 'state_contract_sha256',
                    'speaker_mode', 'frozen_speaker_id'):
            if result['variance'][key] != result['acoustic'][key]:
                raise ValueError(f'VAR/ACO配对{key}不相同')
        summary = {'schema_version': 3, 'interface': INTERFACE,
            'components': {task: {'directory': directories[task],
                'manifest_sha256': sha256_file(stage / directories[task] / 'manifest.json')}
                for task in ('variance', 'acoustic', 'vocoder')}, 'cuda_verified': False}
        (stage / 'suite.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.rename(stage, output)
        return summary
    finally:
        if stage.exists():
            shutil.rmtree(stage)
