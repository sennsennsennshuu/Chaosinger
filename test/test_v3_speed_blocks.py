"""训练提速神经算子与 checkpoint 专项回归。

默认只运行小结构 CPU；CUDA 数值门禁必须由主代理显式设置
CHAOSINGER_V3_SPEED_CUDA=1 后调度。本文件不构造正式 GPU 大模型。
所有浮点门禁保持独立精度预算，既有 ONNX 的 2e-4 阈值不作修改。
"""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import importlib.util
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from basics.config import ModelConfig
from basics.contract import STATE_DIM
from modules.neural.blocks import RMSNorm, RotaryAttention, SequenceStack
from modules.neural.flow import ResidualFlow
from modules.neural.model import ResidualFlow as BaseFlow
from modules.neural.split import AcousticSinger
from test.test_v3_model import fixture_batch, fixture_state


BEFORE = Path('artifacts/training_speed_20261209/before')


def small_config(mode=False, *, layers=1, dropout=0., drop_path=0.):
    """只用于内存中 CPU 夹具，保持真实状态维数与八步 Heun 数学不变。"""
    return ModelConfig(hidden_size=32, num_heads=4, encoder_layers=1,
        state_layers=1, phonator_layers=1, flow_layers=layers,
        ffn_multiplier=2, kernel_size=3, state_stride=2,
        dropout=dropout, drop_path_rate=drop_path, gradient_checkpointing=mode)


def old_rms(x, weight):
    """逐字保留优化前的归约、舍入及增益次序，避免用新实现自证。"""
    scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    return (x.float() * scale).to(x.dtype) * weight.to(x.dtype)


def old_rotate(module, x):
    """按原动态位置公式构造独立参考，不能从新缓存读取参考答案。"""
    pos = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)
    angle = pos[:, None] * module.inv_frequency[None, :]
    cosine, sine = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cosine - b * sine, a * sine + b * cosine), -1).flatten(-2)


def legacy_modules():
    """从冻结 before 加载独立旧块和旧积分，绝不改写运行目录或旧源码。"""
    result = []
    for short in ('blocks', 'model'):
        path = BEFORE / 'modules/neural' / (short + '.py')
        if not path.is_file():
            raise unittest.SkipTest('需要主代理提供的训练提速 before 快照')
        spec = importlib.util.spec_from_file_location('_speed_before_' + short, path)
        module = importlib.util.module_from_spec(spec)
        if short == 'model':
            # 旧模型必须绑定旧 SequenceStack，避免无意拿新块充当 baseline。
            with patch.dict(sys.modules, {'modules.neural.blocks': result[0]}):
                spec.loader.exec_module(module)
        else:
            spec.loader.exec_module(module)
        result.append(module)
    return tuple(result)


def make_flow(mode=False, *, flow_type=ResidualFlow, layers=1, dropout=0., drop_path=0.):
    flow = flow_type(small_config(mode, layers=layers, dropout=dropout, drop_path=drop_path), 8)
    # 激活输出与条件增益，零初始化不能掩盖 hidden/code 断梯度或接线错误。
    with torch.no_grad():
        flow.output.weight.normal_(0., .025)
        for layer in flow.sequence.layers:
            layer.modulation.weight.normal_(0., .01)
    return flow


def flow_inputs(frames=5, *, device='cpu', dtype=torch.float32):
    mask = torch.ones((1, frames), device=device, dtype=torch.bool)
    mask[:, -1] = False
    coarse = torch.randn((1, frames, 8), device=device, dtype=dtype) * .2
    hidden = torch.randn((1, frames, 32), device=device, dtype=dtype) * .2
    code = torch.randn((1, frames, STATE_DIM), device=device, dtype=dtype) * .2
    noise = torch.randn_like(coarse)
    return coarse, hidden, code, mask, noise


def endpoint_gradients(flow, inputs, *, seed=827):
    """同时核对所有条件和全部参数 VJP，而非仅核对最终标量损失。"""
    coarse, hidden, code, mask, noise = inputs
    values = [value.detach().clone().requires_grad_() for value in (coarse, hidden, code, noise)]
    torch.manual_seed(seed)
    output = flow.endpoint(*values[:3], mask, values[3], steps=8)
    probe = torch.linspace(-.7, .9, output.numel(), device=output.device).reshape_as(output)
    gradients = torch.autograd.grad((output * probe).sum(), values + list(flow.parameters()))
    return output.detach(), tuple(value.detach() for value in gradients)


class CpuCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(20261209)

    def assert_gradients_close(self, actual, expected, *, atol=2e-6, rtol=2e-5):
        self.assertEqual(len(actual), len(expected))
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            with self.subTest(gradient=index):
                self.assertTrue(torch.isfinite(left).all())
                torch.testing.assert_close(left, right, atol=atol, rtol=rtol)


class RMSNormSpeedTests(CpuCase):
    def test_fp32_value_and_gradients_match_original(self):
        layer = RMSNorm(32)
        with torch.no_grad():
            layer.weight.normal_(1., .3)
        for scale in (1., 1e-4, 100.):
            with self.subTest(scale=scale):
                x = (torch.randn(2, 7, 32) * scale).requires_grad_()
                probe = torch.randn_like(x)
                actual, expected = layer(x), old_rms(x, layer.weight)
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
                left = torch.autograd.grad((actual * probe).sum(), (x, layer.weight))
                right = torch.autograd.grad((expected * probe).sum(), (x, layer.weight))
                self.assert_gradients_close(left, right, atol=2e-6, rtol=2e-5)

    def test_low_precision_native_dtype_and_original_rounding_budget(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                layer = RMSNorm(32)
                with torch.no_grad():
                    layer.weight.normal_(1., .3)
                x = torch.randn(2, 7, 32, dtype=dtype).requires_grad_()
                probe = torch.randn_like(x)
                native = F.rms_norm
                with patch('modules.neural.blocks.F.rms_norm', wraps=native) as call:
                    actual = layer(x)
                self.assertEqual(actual.dtype, dtype)
                self.assertEqual(call.call_count, 1)
                self.assertEqual(call.call_args.args[2].dtype, dtype)
                # 原公式在归一化和乘权重处分别舍入；融合算子允许两个精度单位。
                tolerance = 2 * torch.finfo(dtype).eps
                expected = old_rms(x, layer.weight)
                torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                left = torch.autograd.grad((actual * probe).sum(), (x, layer.weight))
                right = torch.autograd.grad((expected * probe).sum(), (x, layer.weight))
                self.assert_gradients_close(left, right, atol=tolerance, rtol=tolerance)

    def test_cpu_autocast_preserves_input_dtype_and_finite_gradients(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                projection, norm = nn.Linear(32, 32), RMSNorm(32)
                x = torch.randn(2, 5, 32, requires_grad=True)
                with torch.autocast('cpu', dtype=dtype):
                    projected = projection(x)
                    output = norm(projected)
                self.assertEqual(output.dtype, projected.dtype)
                output.float().square().mean().backward()
                for value in (x.grad, norm.weight.grad, projection.weight.grad):
                    self.assertTrue(torch.isfinite(value).all())
                    self.assertGreater(value.abs().sum().item(), 0.)

    def test_onnx_branch_preserves_original_values_and_gradients_exactly(self):
        layer = RMSNorm(32)
        for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
            with self.subTest(dtype=dtype):
                x = torch.randn(2, 5, 32, dtype=dtype).requires_grad_()
                with patch('torch.onnx.is_in_onnx_export', return_value=True), patch(
                        'modules.neural.blocks.F.rms_norm', side_effect=AssertionError('导出禁止原生算子')):
                    actual = layer(x)
                expected = old_rms(x, layer.weight)
                torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
                left = torch.autograd.grad(actual.sum(), (x, layer.weight))
                right = torch.autograd.grad(expected.sum(), (x, layer.weight))
                self.assert_gradients_close(left, right, atol=0., rtol=0.)


class RotaryCacheSpeedTests(CpuCase):
    def test_dtype_keys_reuse_and_geometric_growth_keep_original_values(self):
        attention = RotaryAttention(32, 4, 0.)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                key = (torch.device('cpu'), dtype)
                for length in (5, 3, 11):
                    x = torch.randn(2, 4, length, 8, dtype=dtype)
                    previous = attention._rope_cache.get(key)
                    actual = attention._rotate(x)
                    torch.testing.assert_close(actual, old_rotate(attention, x), atol=0., rtol=0.)
                    table = attention._rope_cache[key][0]
                    self.assertGreaterEqual(table.shape[0], length)
                    if previous is not None:
                        if length <= previous[0].shape[0]:
                            self.assertEqual(table.data_ptr(), previous[0].data_ptr())
                        else:
                            self.assertGreaterEqual(table.shape[0], 2 * previous[0].shape[0])
        self.assertEqual(len(attention._rope_cache), 3)

    def test_inference_cache_can_be_reused_for_training_backward(self):
        attention = RotaryAttention(32, 4, 0.).eval()
        x, mask = torch.randn(2, 5, 32), torch.ones(2, 5, dtype=torch.bool)
        with torch.inference_mode():
            attention(x, mask)
        for tables in attention._rope_cache.values():
            self.assertTrue(all(not table.is_inference() for table in tables))
        attention.train()
        x.requires_grad_()
        attention(x, mask).square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0.)

    def test_dtype_conversion_invalidates_cache_and_state_dict_stays_strict(self):
        attention = RotaryAttention(32, 4, 0.)
        state = deepcopy(attention.state_dict())
        attention._rotate(torch.randn(1, 4, 5, 8))
        self.assertEqual(set(attention.state_dict()), {'qkv.weight', 'output.weight'})
        attention.load_state_dict(state, strict=True)
        attention.to(dtype=torch.bfloat16)
        self.assertEqual(attention._rope_cache, {})
        x = torch.randn(1, 4, 7, 8, dtype=torch.bfloat16)
        torch.testing.assert_close(attention._rotate(x), old_rotate(attention, x), atol=0., rtol=0.)
        self.assertEqual(set(attention.state_dict()), set(state))
        attention.to(dtype=torch.float32)
        self.assertEqual(attention._rope_cache, {})

    def test_onnx_dynamic_lengths_bypass_existing_cache(self):
        attention = RotaryAttention(32, 4, 0.)
        attention._rotate(torch.randn(1, 4, 5, 8))
        table = attention._rope_cache[(torch.device('cpu'), torch.float32)][0]
        for length in (1, 3, 13):
            with self.subTest(length=length), patch('torch.onnx.is_in_onnx_export', return_value=True):
                x = torch.randn(2, 4, length, 8)
                torch.testing.assert_close(attention._rotate(x), old_rotate(attention, x), atol=0., rtol=0.)
        cached = attention._rope_cache[(torch.device('cpu'), torch.float32)][0]
        self.assertIs(cached, table)
        self.assertEqual(cached.shape[0], 5)

    def test_attention_values_and_all_gradients_match_frozen_original(self):
        old_blocks, _ = legacy_modules()
        actual, expected = RotaryAttention(32, 4, 0.), old_blocks.RotaryAttention(32, 4, 0.)
        expected.load_state_dict(actual.state_dict(), strict=True)
        mask = torch.ones(2, 9, dtype=torch.bool)
        mask[1, -2:] = False
        x = torch.randn(2, 9, 32, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        left, right = actual(x, mask), expected(y, mask)
        torch.testing.assert_close(left, right, atol=0., rtol=0.)
        self.assert_gradients_close(torch.autograd.grad(left.square().sum(), [x, *actual.parameters()]),
            torch.autograd.grad(right.square().sum(), [y, *expected.parameters()]), atol=0., rtol=0.)

    def test_compile_dynamic_attention_backward_does_not_mutate_cache(self):
        torch._dynamo.reset()
        actual, expected = RotaryAttention(32, 4, 0.), RotaryAttention(32, 4, 0.)
        expected.load_state_dict(actual.state_dict())
        actual._rotate(torch.randn(1, 4, 5, 8))
        table = actual._rope_cache[(torch.device('cpu'), torch.float32)][0]
        graphs = []

        def backend(graph, inputs):
            graphs.append(graph)
            return graph.forward

        compiled = torch.compile(actual, backend=backend, dynamic=True, fullgraph=True)
        for length in (5, 11, 3):
            with self.subTest(length=length):
                mask = torch.ones(2, length, dtype=torch.bool)
                mask[1, -1] = False
                x = torch.randn(2, length, 32, requires_grad=True)
                y = x.detach().clone().requires_grad_()
                left, right = compiled(x, mask), expected(y, mask)
                torch.testing.assert_close(left, right, atol=0., rtol=0.)
                self.assert_gradients_close(torch.autograd.grad(left.square().sum(), [x, *actual.parameters()]),
                    torch.autograd.grad(right.square().sum(), [y, *expected.parameters()]), atol=0., rtol=0.)
        self.assertEqual(len(graphs), 1)
        self.assertIs(actual._rope_cache[(torch.device('cpu'), torch.float32)][0], table)
        self.assertEqual(table.shape[0], 5)


class CheckpointSpeedTests(CpuCase):
    def test_checkpoint_mode_validation_rejects_truthy_strings_and_integers(self):
        for mode in ('true', 'false', 'all', '', None, 0, 1):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, 'gradient_checkpointing'):
                SequenceStack(small_config(mode), 1)
            with self.subTest(flow_mode=mode), self.assertRaisesRegex(ValueError, 'gradient_checkpointing'):
                make_flow(mode)

    def test_checkpoint_mode_call_counts_for_stack_loss_and_eight_step_integral(self):
        for mode in (False, True, 'flow_only'):
            with self.subTest(mode=mode):
                stack = SequenceStack(small_config(mode), 2).train()
                x = torch.randn(1, 5, 32, requires_grad=True)
                mask = torch.ones(1, 5, dtype=torch.bool)
                with patch('modules.neural.blocks.checkpoint', wraps=checkpoint) as layers:
                    stack(x, mask)
                self.assertEqual(layers.call_count, 2 if mode is True else 0)
                flow, inputs = make_flow(mode, layers=2).train(), flow_inputs()
                coarse, hidden, code, mask, noise = inputs
                with patch('modules.neural.blocks.checkpoint', wraps=checkpoint) as layers, patch(
                        'modules.neural.model.checkpoint', wraps=checkpoint) as steps:
                    flow.training_loss(torch.randn_like(coarse), coarse, hidden, code, mask)
                self.assertEqual(layers.call_count, 2 if mode is True else 0)
                self.assertEqual(steps.call_count, 0)
                with patch('modules.neural.blocks.checkpoint', wraps=checkpoint) as layers, patch(
                        'modules.neural.model.checkpoint', wraps=checkpoint) as steps, patch.object(
                        flow, 'velocity', wraps=flow.velocity) as velocity:
                    flow.endpoint(*inputs, steps=8)
                self.assertEqual(steps.call_count, 0 if mode is False else 8)
                self.assertEqual(layers.call_count, 0)
                self.assertEqual(velocity.call_count, 16)

    def test_eight_step_values_rng_and_all_gradients_match_frozen_original(self):
        _, old_model = legacy_modules()
        for dropout, drop_path in ((0., 0.), (.15, .1)):
            config = small_config(False, dropout=dropout, drop_path=drop_path)
            expected = old_model.ResidualFlow(config, 8).train()
            with torch.no_grad():
                expected.output.weight.normal_(0., .025)
                expected.sequence.layers[0].modulation.weight.normal_(0., .01)
            inputs = flow_inputs()
            right, right_gradients = endpoint_gradients(expected, inputs)
            for mode in (False, True, 'flow_only'):
                with self.subTest(mode=mode, dropout=dropout, drop_path=drop_path):
                    actual = make_flow(mode, dropout=dropout, drop_path=drop_path).train()
                    actual.load_state_dict(expected.state_dict(), strict=True)
                    left, left_gradients = endpoint_gradients(actual, inputs)
                    torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5)
                    self.assert_gradients_close(left_gradients, right_gradients)
                    for index in (0, 1, 2):
                        self.assertGreater(left_gradients[index].abs().sum().item(), 0.)
                    self.assertEqual(set(actual.state_dict()), set(expected.state_dict()))
                    self.assertEqual(sum(p.numel() for p in actual.parameters()),
                                     sum(p.numel() for p in expected.parameters()))

    def test_original_and_context_flow_training_loss_modes_match(self):
        for flow_type in (BaseFlow, ResidualFlow):
            reference = make_flow(False, flow_type=flow_type)
            inputs = flow_inputs()
            coarse, hidden, code, mask, noise = inputs
            results = []
            for mode in (False, True, 'flow_only'):
                actual = make_flow(mode, flow_type=flow_type)
                actual.load_state_dict(reference.state_dict(), strict=True)
                hidden_input = hidden.detach().clone().requires_grad_()
                code_input = code.detach().clone().requires_grad_()
                torch.manual_seed(381)
                kwargs = {'loss_mask': mask & (torch.arange(mask.shape[1])[None] > 0)} if flow_type is ResidualFlow else {}
                loss = actual.training_loss(noise, coarse, hidden_input, code_input, mask, **kwargs)
                gradients = torch.autograd.grad(loss, [hidden_input, code_input, *actual.parameters()])
                results.append((loss.detach(), gradients))
            for loss, gradients in results[1:]:
                torch.testing.assert_close(loss, results[0][0], atol=0., rtol=0.)
                self.assert_gradients_close(gradients, results[0][1])

    def test_eval_no_grad_and_onnx_paths_never_checkpoint(self):
        for mode in (True, 'flow_only'):
            for disabled_by in ('eval', 'no_grad', 'onnx'):
                with self.subTest(mode=mode, disabled_by=disabled_by):
                    flow = make_flow(mode)
                    flow.train(disabled_by != 'eval')
                    context = torch.no_grad() if disabled_by == 'no_grad' else nullcontext()
                    export = patch('torch.onnx.is_in_onnx_export', return_value=True) if disabled_by == 'onnx' else nullcontext()
                    with context, export, patch('modules.neural.model.checkpoint', side_effect=AssertionError('积分重算未禁用')), patch(
                            'modules.neural.blocks.checkpoint', side_effect=AssertionError('层重算未禁用')):
                        flow.endpoint(*flow_inputs(), steps=8)

    def test_flow_only_keeps_real_backbone_out_of_backward_recomputation(self):
        for mode in (False, True, 'flow_only'):
            with self.subTest(mode=mode):
                config = SimpleNamespace(schema_version=3, model=small_config(mode),
                    audio={'sample_rate': 44100, 'hop_size': 512, 'num_mels': 8})
                actual = AcousticSinger(config, 8, 2, 1).train()
                with torch.no_grad():
                    actual.flow.output.weight.normal_(0., .025)
                batch = fixture_batch(frames=8, batch_size=1)
                counts, handles = {}, []
                for name in ('encoder', 'state_encoder', 'phonator'):
                    counts[name] = 0

                    def count(module, args, key=name):
                        counts[key] += 1

                    handles.append(getattr(actual, name).layers[0].register_forward_pre_hook(count))
                try:
                    output = actual(batch, torch.full((1, 8), 220.), batch['frame_mask'], fixture_state(batch))
                    endpoint = actual.flow.endpoint(output['normalized_mel'], output['flow_hidden'],
                        output['code'], batch['frame_mask'], torch.randn_like(output['normalized_mel']), steps=8)
                    endpoint.square().mean().backward()
                    self.assertEqual(counts, dict.fromkeys(counts, 2 if mode is True else 1))
                    self.assertTrue(torch.isfinite(actual.phone.weight.grad).all())
                    self.assertGreater(actual.phone.weight.grad.abs().sum().item(), 0.)
                finally:
                    for handle in handles:
                        handle.remove()

    def test_compiled_velocity_callable_preserves_state_and_eight_step_backward(self):
        for mode in (True, 'flow_only'):
            with self.subTest(mode=mode):
                torch._dynamo.reset()
                actual, expected = make_flow(mode), make_flow(mode)
                expected.load_state_dict(actual.state_dict(), strict=True)
                state_names = tuple(actual.state_dict())
                # 主代理保留原实例、仅替换绑定方法；积分通过显式关键字避免内层嵌套重算。
                original_velocity = actual.velocity
                actual.velocity = torch.compile(original_velocity, backend='eager', dynamic=True, fullgraph=True)
                try:
                    for length in (5, 9):
                        inputs = flow_inputs(length)
                        left, left_gradients = endpoint_gradients(actual, inputs)
                        right, right_gradients = endpoint_gradients(expected, inputs)
                        torch.testing.assert_close(left, right, atol=0., rtol=0.)
                        self.assert_gradients_close(left_gradients, right_gradients, atol=0., rtol=0.)
                    # 单次训练损失的默认关键字分支也必须允许同一 compiled callable。
                    torch.manual_seed(931)
                    loss = actual.training_loss(inputs[4], *inputs[:4])
                    loss.backward()
                    self.assertEqual(tuple(actual.state_dict()), state_names)
                    self.assertFalse(any('_orig_mod' in name for name in actual.state_dict()))
                finally:
                    # ONNX tracing 使用原始绑定方法，避免把 Dynamo 包装交给旧 tracer。
                    actual.velocity = original_velocity

    def test_compiled_dynamic_endpoint_checkpoint_boundary(self):
        torch._dynamo.reset()
        actual, expected = make_flow('flow_only'), make_flow('flow_only')
        expected.load_state_dict(actual.state_dict(), strict=True)
        compiled = torch.compile(actual.endpoint, backend='eager', dynamic=True, fullgraph=True)
        for length in (4, 7):
            with self.subTest(length=length):
                inputs = flow_inputs(length)
                left = compiled(*inputs, steps=2)
                right = expected.endpoint(*inputs, steps=2)
                torch.testing.assert_close(left, right, atol=0., rtol=0.)
                self.assert_gradients_close(torch.autograd.grad(left.square().sum(), list(actual.parameters())),
                    torch.autograd.grad(right.square().sum(), list(expected.parameters())), atol=0., rtol=0.)


class OperatorExport(nn.Module):
    """只导出本次改动的算子链，显式启用动态 batch/时间轴。"""
    def __init__(self):
        super().__init__()
        self.norm, self.attention = RMSNorm(32), RotaryAttention(32, 4, 0.)

    def forward(self, x, mask):
        return self.attention(self.norm(x), mask)


class OnnxSpeedTests(CpuCase):
    @unittest.skipUnless(importlib.util.find_spec('onnx') and importlib.util.find_spec('onnxruntime'), '需要 ONNX 与 CPU ORT')
    def test_real_dynamic_cpu_onnx_keeps_original_export_tolerance(self):
        import onnx
        import onnxruntime as ort
        module = OperatorExport().eval()
        # 用更长的 eager 预热诱发缓存，确保导出没有把已有表或长度烘焙进图。
        module(torch.randn(2, 17, 32), torch.ones(2, 17, dtype=torch.bool))
        output = io.BytesIO()
        torch.onnx.export(module, (torch.randn(2, 5, 32), torch.ones(2, 5, dtype=torch.bool)),
            output, opset_version=18, dynamo=False, input_names=['x', 'mask'], output_names=['output'],
            dynamic_axes={'x': {0: 'batch', 1: 'frames'}, 'mask': {0: 'batch', 1: 'frames'},
                          'output': {0: 'batch', 1: 'frames'}})
        graph = onnx.load_model_from_string(output.getvalue())
        self.assertNotIn('RMSNormalization', {node.op_type for node in graph.graph.node})
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 2
        session = ort.InferenceSession(output.getvalue(), options, providers=['CPUExecutionProvider'])
        for batch, frames in ((1, 9), (2, 13), (1, 1)):
            with self.subTest(batch=batch, frames=frames):
                x, mask = torch.randn(batch, frames, 32), torch.ones(batch, frames, dtype=torch.bool)
                if frames > 1:
                    mask[-1, -1] = False
                actual = torch.from_numpy(session.run(None, {'x': x.numpy(), 'mask': mask.numpy()})[0])
                # 严格沿用现有部署门禁阈值，不因融合算子引入额外宽松预算。
                torch.testing.assert_close(actual, module(x, mask), atol=2e-4, rtol=2e-4)


@unittest.skipUnless(os.environ.get('CHAOSINGER_V3_SPEED_CUDA') == '1', 'CUDA 数值门禁由主代理显式调度')
class CudaSpeedOperatorTests(CpuCase):
    def test_cuda_rmsnorm_preserves_outer_autocast_with_learned_gain(self):
        """投影产生的低精度激活与非单位增益一起进入归一化；离开后仍须自动混精。"""
        self.assertTrue(torch.cuda.is_available())
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                norm = RMSNorm(32).cuda()
                with torch.no_grad():
                    norm.weight.normal_(1., .3)
                x = torch.randn(2, 11, 32, device='cuda', requires_grad=True)
                projection = nn.Linear(32, 32).cuda()
                with torch.autocast('cuda', dtype=dtype):
                    hidden = projection(x)
                    actual = norm(hidden)
                    self.assertEqual(hidden.dtype, dtype)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertEqual(projection(x).dtype, dtype)
                expected = old_rms(hidden, norm.weight)
                tolerance = 2 * torch.finfo(dtype).eps
                torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                actual.float().square().mean().backward()
                for grad in (norm.weight.grad, projection.weight.grad, x.grad):
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(grad.abs().sum().item(), 0.)

    def test_cuda_rmsnorm_original_values_gradients_and_dtype(self):
        self.assertTrue(torch.cuda.is_available())
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                norm = RMSNorm(32).cuda()
                x = torch.randn(2, 11, 32, device='cuda', dtype=dtype).requires_grad_()
                probe = torch.randn_like(x)
                with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                    actual = norm(x)
                expected = old_rms(x, norm.weight)
                self.assertEqual(actual.dtype, dtype)
                tolerance = 2e-4 if dtype == torch.float32 else 2 * torch.finfo(dtype).eps
                torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                self.assert_gradients_close(torch.autograd.grad((actual * probe).sum(), (x, norm.weight)),
                    torch.autograd.grad((expected * probe).sum(), (x, norm.weight)), atol=tolerance, rtol=tolerance)

    def test_cuda_cpu_rotary_cache_values_gradients_and_device_keys(self):
        self.assertTrue(torch.cuda.is_available())
        attention = RotaryAttention(32, 4, 0.).cuda()
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.randn(2, 4, 11, 8, device='cuda', dtype=dtype, requires_grad=True)
                left, right = attention._rotate(x), old_rotate(attention, x)
                torch.testing.assert_close(left, right, atol=0., rtol=0.)
                self.assert_gradients_close(torch.autograd.grad(left.sum(), x),
                    torch.autograd.grad(right.sum(), x), atol=0., rtol=0.)
                self.assertIn((x.device, dtype), attention._rope_cache)
                cpu = x.detach().cpu()
                tolerance = 2e-4 if dtype == torch.float32 else 2 * torch.finfo(dtype).eps
                reference = old_rotate(RotaryAttention(32, 4, 0.), cpu)
                torch.testing.assert_close(left.cpu(), reference, atol=tolerance, rtol=tolerance)


if __name__ == '__main__':
    unittest.main(verbosity=2)
