"""真实 Trainer 训练编译入口的 CPU 集成门禁。

使用内部小 VAR/ACO、真实训练目标及八步 coupled 编排，不加载数据集或声码器资产。
只将编译后端替换为真实 aot_eager；记录后端建图，禁止空包装冒充编译和验证误入编译图。
保存和验证执行真实 Trainer 方法，磁盘提交、预先分批的验证输入与声码器边界留在内存。
同一模型顺序重放 eager 参考，对齐 RNG、逐项目标和参数梯度，不额外复制一套训练模型。
运行时由调度方预设 OMP_NUM_THREADS=2、MKL_NUM_THREADS=2，两个项目须在各自根目录串行运行。
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import deepcopy
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from basics.config import Config
from modules.neural.split import AcousticSinger, VarianceSinger
from test.test_v3_model import fixture_batch, fixture_state
from test.test_v3_speed_blocks import small_config
from training.runner import Trainer, _TrainingGraph


def compile_fixture(task, mode):
    """只在内存缩小结构，保留真实配置、32 维状态和完整八步积分。"""
    config = Config(task=task)
    config.model = small_config(mode)
    config.audio['num_mels'] = 8
    config.training.device = config.training.validation_device = 'cpu'
    config.training.precision = 'fp32'
    config.training.compile = True
    config.training.compile_mode = 'default'
    config.training.validation_cpu_threads = 2
    # 本门禁隔离编译接线；随机增益与条件抖动由各自专项验收。
    config.training.oral_gain_probability = 0.
    config.training.aco_state_jitter_std_min = config.training.aco_state_jitter_std_max = 0.
    config.training.waveform_samples = config.training.flow_endpoint_samples = 1
    config.loss.flow_start_step = config.loss.waveform_start_step = config.loss.flow_endpoint_start_step = 0
    config.loss.flow_warmup_steps = config.loss.waveform_warmup_steps = config.loss.flow_endpoint_warmup_steps = 1
    config.loss.waveform = config.loss.flow_endpoint = 1.
    model_type = AcousticSinger if task == 'acoustic' else VarianceSinger
    model = model_type(config, 8, 2, 1).cpu().train()
    if task == 'acoustic':
        # 非零输出及 FiLM 防止零初始化掩盖 compiled Flow 到主干的断梯度。
        with torch.no_grad():
            model.flow.output.weight.normal_(0., .025)
            for layer in model.flow.sequence.layers:
                layer.modulation.weight.normal_(0., .01)
    owner = object.__new__(Trainer)
    owner.config, owner.model = config, model
    owner.device = owner.validation_device = torch.device('cpu')
    owner.rank, owner.world_size, owner.distributed = 0, 1, False
    owner.step = owner.microbatch = owner.ema_updates = 0
    owner.teacher = owner.monitor = None
    # 仅替代大型声码器接口；Flow、裁窗、噪声寻址与损失合并均执行真实代码。
    owner.vocoder = SimpleNamespace(generator=SimpleNamespace(
        upp=512, source_phase=lambda f0: f0.new_zeros(f0.shape[0], 1, f0.shape[1] * 512)))
    owner.optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    owner.ema = deepcopy(model.state_dict())
    # ID 表与实际构造的 8 音素、2 歌手、1 语言一致，保存夹具也保留完整映射。
    owner.train = SimpleNamespace(tables={
        'vocabulary': {'<pad>': 0, **{'test:' + str(index): index for index in range(1, 8)}},
        'speakers': {'s0': 0, 's1': 1}, 'languages': {'test': 0}})
    owner.sampler = SimpleNamespace(consumed_batches=0, state_dict=lambda: {'consumed_batches': 0})
    owner.data_identity = owner.code_identity = {'fixture': 'compile_cpu'}
    owner.teacher_identity = owner.initialization = None
    owner.output = Path('test')
    owner.graph = _TrainingGraph(owner)
    owner.wrapped = owner.graph
    return owner


def compile_batch(frames):
    """构造完整合法、同一设备的已分批监督；不访问录音、缓存或正式资产。"""
    batch = fixture_batch(frames=frames, batch_size=1)
    mask = batch['frame_mask']
    state = fixture_state(batch)
    batch.update(state=state, state_target=state.clone(), state_weight=torch.ones_like(state),
        f0=torch.full(mask.shape, 440.), voiced=mask.clone(), audio_frame_mask=mask.clone(),
        mel=torch.randn(1, frames, 8) * .1 - 5.,
        macro_env=torch.full((1, frames, 12), .02),
        oral_polarity=torch.zeros(1, frames, 4, dtype=torch.long),
        oral_polarity_weight=torch.ones(1, frames, 4),
        waveform=torch.randn(1, frames * 512) * .01,
        token_durations=torch.stack([(batch['mel2ph'] == index).sum(1) for index in (1, 2, 3)], 1))
    return batch


class AotCompileProbe:
    """记录真实 AOT callable 的调用；验证阶段一旦误调用就直接失败。"""
    def __init__(self, case):
        from torch._dynamo.backends.registry import lookup_backend

        self.case, self.real_compile = case, torch.compile
        self.real_backend = lookup_backend('aot_eager')
        self.entries, self.forbidden = {}, False

    def compile(self, function, **options):
        self.case.assertEqual(options, {'dynamic': True, 'mode': 'default'})
        name = function.__name__
        self.case.assertNotIn(name, self.entries)
        entry = SimpleNamespace(target=function, calls=[], graphs=0)
        self.entries[name] = entry

        def backend(graph, inputs):
            # 完整委托官方 AOTAutograd 后端；不返回 graph.forward 或手工 eager 替身。
            result = self.real_backend(graph, inputs)
            entry.graphs += 1
            return result

        # fullgraph 比正式默认更严格，禁止 graph break 伪装为编译成功。
        compiled = self.real_compile(function, backend=backend, fullgraph=True, **options)

        def invoke(*args, **kwargs):
            if self.forbidden:
                raise AssertionError('验证、无梯度或 ONNX 路径调用了 compiled ' + name)
            entry.calls.append(dict(kwargs))
            return compiled(*args, **kwargs)

        return invoke

    def counts(self):
        return {name: len(entry.calls) for name, entry in self.entries.items()}

    def assert_backend_used(self, names=None):
        """必须确实生成 AOT 图；仅进入 invoke 并不能证明训练没有回退。"""
        for name in self.entries if names is None else names:
            self.case.assertGreater(self.entries[name].graphs, 0, name + ' 未生成 AOT 图')


@contextmanager
def lightweight_vocoder():
    """仅隔离波形渲染/谱损失的重量，保留从音频到 Mel 和微观头的真实 VJP。"""
    def render(vocoder, source, parameters, mel, f0, voiced, mask, noise, *, phase):
        values = mel.mean(-1) * .1 + parameters[..., 0].tanh() * .05
        return values.repeat_interleave(vocoder.generator.upp, 1) + noise[:, 0] * .001

    def objective(predicted, target, *args, **kwargs):
        return {'wave_stft': (predicted - target).square().mean()}

    with patch('training.waveform_training.render_acoustic_waveform', side_effect=render), patch(
            'training.waveform_training.waveform_objectives', side_effect=objective):
        yield


class RunnerCompileIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(20261210)
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        # 本门禁对同一图先检查波形分项 VJP，再反向总损失；AOT 默认的
        # buffer donation 仅允许一次反向，因此只在诊断测试关闭该内存优化。
        from torch._functorch import config as aot_config
        donation = aot_config.patch(donated_buffer=False)
        donation.__enter__()
        self.addCleanup(donation.__exit__, None, None, None)
        # 同一 suite 的真实 CUDA 项可能已初始化设备。Dynamo 保存现有 RNG 时
        # 仍调用幂等 _lazy_init；允许读取已有设备，但绝不在本专项新建 CUDA 状态。
        initialized = torch.cuda.is_initialized()
        lazy_init = torch.cuda._lazy_init
        def no_new_cuda_state():
            if not initialized:
                raise AssertionError('CPU 专项禁止初始化 CUDA')
            return lazy_init()
        self.addCleanup(lambda: self.assertEqual(torch.cuda.is_initialized(), initialized))
        self.cuda_guard = patch('torch.cuda._lazy_init', side_effect=no_new_cuda_state)
        self.cuda_guard.start()
        self.addCleanup(self.cuda_guard.stop)
        # Dynamo 在 CPU 编译时也会按硬件可用性采集 CUDA RNG；本专项只测 CPU 图。
        self.available_guard = patch('torch.cuda.is_available', return_value=False)
        self.available_guard.start()
        self.addCleanup(self.available_guard.stop)

    def configure(self, owner):
        """真实配置入口必须保留模型实例、forward 绑定和优化器参数对象。"""
        model, forward = owner.model, owner.model.forward
        parameters = tuple(model.parameters())
        names = tuple(model.state_dict())
        probe = AotCompileProbe(self)
        with patch('training.runner.torch.compile', side_effect=probe.compile):
            Trainer._configure_training_execution(owner)
        self.assertIs(owner.model, model)
        self.assertEqual(owner.model.forward, forward)
        self.assertEqual(tuple(map(id, parameters)), tuple(map(id, owner.model.parameters())))
        self.assertEqual(tuple(map(id, parameters)), tuple(
            id(parameter) for group in owner.optimizer.param_groups for parameter in group['params']))
        self.assertEqual(tuple(owner.model.state_dict()), names)
        expected = {'render_external', 'velocity'} if hasattr(model, 'flow') else {'forward'}
        self.assertEqual(set(probe.entries), expected)
        if 'forward' in probe.entries:
            self.assertEqual(probe.entries['forward'].target, forward)
        return probe, names

    def assert_nonzero_gradient(self, value, label):
        self.assertIsNotNone(value, label)
        self.assertTrue(torch.isfinite(value).all(), label)
        self.assertGreater(value.abs().sum().item(), 0., label)

    def assert_eager_training_matches(self, owner, probe, batch, rng_before, terms, output):
        """已完成 compiled 反向后，顺序复用原模型和输入重放真实 eager Trainer.loss。

        不修改权重、不创建第二套训练模型；仅克隆小夹具的结果与梯度。
        RNG 精确重放保证 Flow 随机起点、时间采样和 coupled 噪声可直接比较。
        """
        expected_terms = {name: value.detach().clone() for name, value in terms.items()}
        output_names = ('coarse_normalized_mel', 'flow_hidden', 'code', 'source_filter') if (
            owner.config.task == 'acoustic') else ('state', 'f0', 'duration_logits')
        expected_output = {name: output[name].detach().clone() for name in output_names}
        expected_gradients = {name: None if parameter.grad is None else parameter.grad.detach().clone()
            for name, parameter in owner.model.named_parameters()}
        rng_after = torch.get_rng_state().clone()
        counts = probe.counts()
        flow = getattr(owner.model, 'flow', None)
        velocity = patch.object(flow, 'velocity', probe.entries['velocity'].target) if (
            flow is not None) else nullcontext()
        core = patch.object(owner.model, 'render_external', probe.entries['render_external'].target) if (
            flow is not None) else nullcontext()
        try:
            owner.model.zero_grad(set_to_none=True)
            torch.set_rng_state(rng_before)
            # 只在参考计算期间恢复原绑定方法；真实测试路径始终经 configure 生成的 callable。
            forward = probe.entries['forward'].target if flow is None else owner.model.forward
            with patch.object(owner, '_model_forward', forward), velocity, core:
                eager_terms, eager_output = Trainer.loss(owner, batch)
                self.assertEqual(set(eager_terms), set(expected_terms))
                for name, expected in expected_terms.items():
                    torch.testing.assert_close(eager_terms[name].detach(), expected,
                        atol=2e-6, rtol=2e-5, msg='eager 训练目标不同：' + name)
                for name, expected in expected_output.items():
                    torch.testing.assert_close(eager_output[name].detach(), expected,
                        atol=2e-6, rtol=2e-5, msg='eager 训练输出不同：' + name)
                eager_terms['total'].backward()
            for name, parameter in owner.model.named_parameters():
                expected = expected_gradients[name]
                if expected is None:
                    self.assertIsNone(parameter.grad, 'compiled/eager 梯度可达性不同：' + name)
                else:
                    self.assertIsNotNone(parameter.grad, 'eager 参数断梯度：' + name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    torch.testing.assert_close(parameter.grad, expected,
                        atol=2e-6, rtol=2e-5, msg='eager 参数梯度不同：' + name)
            self.assertEqual(probe.counts(), counts)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_after), 'compiled/eager RNG 消费不同')
        finally:
            torch.set_rng_state(rng_after)

    def assert_original_saved_keys(self, owner, names):
        """真实 Trainer.save 组装 payload，内存中接管最终提交并严格加载原模型。"""
        owner.model.zero_grad(set_to_none=True)
        owner.manager = SimpleNamespace(save=lambda payload: payload)
        # 不创建运行目录与锁；仅跳过文件绑定，保存时钟/梯度/原键检查仍运行。
        with patch.object(owner, '_assert_output_binding'):
            payload = Trainer.save(owner)
        for key in ('model', 'ema'):
            self.assertEqual(tuple(payload[key]), names)
            self.assertFalse(any('_orig_mod' in name for name in payload[key]))
        stream = io.BytesIO()
        torch.save({'model': payload['model'], 'ema': payload['ema']}, stream)
        stream.seek(0)
        saved = torch.load(stream, map_location='cpu', weights_only=True)
        # 使用真正未包装的新模型验收 strict=True，而非仅比较键名字符串。
        model_type = type(owner.model)
        restored = model_type(owner.config, 8, 2, 1).cpu()
        for key, expected_state in (('model', owner.model.state_dict()), ('ema', owner.ema)):
            restored.load_state_dict(saved[key], strict=True)
            for name, expected in expected_state.items():
                torch.testing.assert_close(restored.state_dict()[name], expected, atol=0., rtol=0.)

    def assert_validation_is_eager(self, owner, probe, batch):
        """真实 validate 交换 EMA、执行模型及 coupled、恢复权重/RNG；编译调用为零。"""
        before = deepcopy(owner.model.state_dict())
        rng = torch.get_rng_state().clone()
        counts = probe.counts()
        owner.valid = [batch]
        owner.ema = deepcopy(before)
        owner.ema['phone.weight'].add_(.001)
        probe.forbidden = True
        flow = getattr(owner.model, 'flow', None)
        endpoint = patch.object(flow, 'endpoint', wraps=flow.endpoint) if flow is not None else nullcontext()
        with patch('training.runner.collate_v3', side_effect=lambda samples: samples[0]), patch(
                'training.runner.atomic_json') as commit, endpoint as called:
            result = Trainer.validate(owner)
        self.assertEqual(result['weights'], 'ema')
        self.assertEqual(result['samples'], 1)
        commit.assert_called_once()
        self.assertEqual(probe.counts(), counts)
        if flow is not None:
            self.assertEqual(called.call_count, 1)
            self.assertEqual(called.call_args.kwargs['steps'], 8)
        self.assertTrue(owner.model.training)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        for name, value in owner.model.state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0., rtol=0.)
        probe.forbidden = False

    def test_compile_disabled_keeps_real_var_and_aco_callables(self):
        for task in ('variance', 'acoustic'):
            with self.subTest(task=task):
                owner = compile_fixture(task, 'flow_only')
                owner.config.training.compile = False
                original_velocity = getattr(getattr(owner.model, 'flow', None), 'velocity', None)
                with patch('training.runner.torch.compile', side_effect=AssertionError('关闭编译仍配置了编译器')):
                    Trainer._configure_training_execution(owner)
                self.assertEqual(owner._model_forward, owner.model.forward)
                if original_velocity is not None:
                    self.assertEqual(owner.model.flow.velocity, original_velocity)

    def test_var_dynamic_training_backward_save_and_real_validation(self):
        for mode in (False, True, 'flow_only'):
            with self.subTest(mode=mode):
                torch._dynamo.reset()
                owner = compile_fixture('variance', mode)
                probe, names = self.configure(owner)
                for frames in (8, 12):
                    batch = compile_batch(frames)
                    owner.model.zero_grad(set_to_none=True)
                    rng_before = torch.get_rng_state().clone()
                    terms, output = Trainer.loss(owner, batch)
                    self.assertTrue(torch.isfinite(terms['total']))
                    terms['total'].backward()
                    self.assert_nonzero_gradient(owner.model.phone.weight.grad, 'VAR phone')
                    self.assert_nonzero_gradient(owner.model.prior.pitch.weight.grad, 'VAR pitch')
                    self.assert_eager_training_matches(owner, probe, batch, rng_before, terms, output)
                self.assertEqual(len(probe.entries['forward'].calls), 2)
                probe.assert_backend_used()
                self.assert_original_saved_keys(owner, names)
                self.assert_validation_is_eager(owner, probe, batch)

    def test_aco_dynamic_training_coupled_backward_save_and_real_validation(self):
        for mode in (False, True, 'flow_only'):
            with self.subTest(mode=mode):
                torch._dynamo.reset()
                owner = compile_fixture('acoustic', mode)
                probe, names = self.configure(owner)
                with lightweight_vocoder():
                    for frames in (48, 52):
                        batch = compile_batch(frames)
                        owner.model.zero_grad(set_to_none=True)
                        rng_before = torch.get_rng_state().clone()
                        first_call = len(probe.entries['velocity'].calls)
                        with patch.object(owner.model.flow, 'endpoint', wraps=owner.model.flow.endpoint) as endpoint:
                            terms, output = Trainer.loss(owner, batch)
                        self.assertEqual(endpoint.call_count, 1)
                        self.assertEqual(endpoint.call_args.kwargs['steps'], 8)
                        # 反向重算前严格计数：一次流匹配 + 八个 Heun 步各两次真实 compiled 速度场。
                        forward_calls = probe.entries['velocity'].calls[first_call:]
                        self.assertEqual(len(forward_calls), 17)
                        self.assertEqual(sum(options.get('checkpoint_layers') is False
                            for options in forward_calls), 16)
                        self.assert_nonzero_gradient(terms['flow_endpoint'].detach(), 'coupled endpoint loss')
                        self.assert_nonzero_gradient(terms['wave_stft'].detach(), 'coupled waveform loss')
                        # 单独对 coupled 波形项求 VJP，不能用总损失中的 coarse/flow 分项掩盖断图。
                        targets = (output['coarse_normalized_mel'], output['flow_hidden'],
                            owner.model.mel.weight, owner.model.phone.weight,
                            owner.model.flow.output.weight, owner.model.source_filter.weight)
                        gradients = torch.autograd.grad(terms['wave_stft'], targets, retain_graph=True)
                        for name, value in zip(('coarse', 'hidden', 'mel', 'phone', 'flow', 'micro'), gradients, strict=True):
                            self.assert_nonzero_gradient(value, 'coupled ' + name)
                        terms['total'].backward()
                        self.assert_nonzero_gradient(owner.model.phone.weight.grad, 'ACO total')
                        self.assert_eager_training_matches(owner, probe, batch, rng_before, terms, output)
                    self.assertEqual(len(probe.entries['render_external'].calls), 2)
                    probe.assert_backend_used()
                    calls = probe.entries['velocity'].calls
                    self.assertTrue(any('checkpoint_layers' not in options for options in calls))
                    self.assertGreaterEqual(sum(options.get('checkpoint_layers') is False for options in calls), 32)
                    self.assert_original_saved_keys(owner, names)
                    self.assert_validation_is_eager(owner, probe, batch)

    def test_aco_compiled_core_keeps_gain_pair_and_shared_state_jitter(self):
        owner = compile_fixture('acoustic', 'flow_only')
        owner.config.training.oral_gain_probability = 1.
        owner.config.training.aco_state_jitter_std_min = .01
        owner.config.training.aco_state_jitter_std_max = .02
        probe, _ = self.configure(owner)
        batch = compile_batch(48)
        truth = batch['state_target'].clone()
        before = torch.get_rng_state().clone()
        with lightweight_vocoder():
            terms, output = Trainer.loss(owner, batch)
            self.assertIn('oral_gain', output, '不能用关闭随机增强来绕过编译问题')
            self.assertEqual(len(probe.entries['render_external'].calls), 2)
            calls = probe.entries['render_external'].calls
            self.assertIs(calls[0]['state_jitter'], calls[1]['state_jitter'])
            self.assertGreater(calls[0]['state_jitter'].abs().sum().item(), 0.)
            terms['total'].backward()
            probe.assert_backend_used()
            self.assert_eager_training_matches(owner, probe, batch, before, terms, output)
        torch.testing.assert_close(batch['state_target'], truth, atol=0., rtol=0.)

    def test_flow_training_wrapper_bypasses_compile_for_eval_no_grad_and_onnx(self):
        owner = compile_fixture('acoustic', 'flow_only')
        probe, _ = self.configure(owner)
        flow = owner.model.flow
        eager = probe.entries['velocity'].target
        coarse = torch.randn(1, 5, 8)
        hidden, code = torch.randn(1, 5, 32), torch.randn(1, 5, 32)
        mask, time = torch.ones(1, 5, dtype=torch.bool), torch.full((1,), .5)
        args = (coarse, time, hidden, coarse, code, mask)
        actual = flow.velocity(*args, checkpoint_layers=False)
        torch.testing.assert_close(actual, eager(*args, checkpoint_layers=False), atol=2e-6, rtol=2e-5)
        self.assertEqual(probe.entries['velocity'].calls, [{'checkpoint_layers': False}])
        probe.assert_backend_used(('velocity',))
        probe.forbidden = True
        for disabled_by in ('eval', 'no_grad', 'onnx'):
            with self.subTest(disabled_by=disabled_by):
                flow.train(disabled_by != 'eval')
                context = torch.no_grad() if disabled_by == 'no_grad' else nullcontext()
                export = patch('torch.onnx.is_in_onnx_export', return_value=True) if disabled_by == 'onnx' else nullcontext()
                with context, export:
                    actual = flow.velocity(*args, checkpoint_layers=False)
                    expected = eager(*args, checkpoint_layers=False)
                torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
        self.assertEqual(len(probe.entries['velocity'].calls), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
