"""Acoustic 批化、可释放 Hann 缓存及 fused AdamW 的 CPU 两线程回归。

逐句 golden 封存自提速前的完整编排，绝不反调生产批化路径。Flow 使用真实
八步 Heun、完整注意力与卷积；声码器编排用可微替身隔离大型权重依赖，
另有真实波形损失及原有 PC-NSF 门禁共同检查 VJP。不启动 CUDA 或正式训练。
"""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from datetime import timedelta
import multiprocessing as mp
import tempfile
import time
import traceback
import gc
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch
from torch import nn
from torch.nn import functional as F

from basics.config import Config
from basics.contract import STATE_INDEX, decode_state
from modules.neural.flow import ResidualFlow
from modules.optimizer.muon import AdamWLinear, adamw_args_for_device
from training.context import loss_frame_mask
from training.optimizers import MUON_CLASS, build_optimizer, optimizer_routing_report, validate_optimizer_state
from training.physical_objective import ramp
from training.waveform_losses import (
    _hann_window, _spectrum, clear_hann_window_cache, waveform_objectives, weighted_mean,
)
from training.waveform_training import (
    _positive_samples, audio_visible_mask, choose_windows, coupled_waveform_objectives, window_context,
)
from utils.checkpoint import CheckpointError


def _config(wave=2, flow=2):
    """只在内存缩小测试结构，正式配置、八步积分及音频时基均保持原文件。"""
    config = Config(task='acoustic')
    config.audio['num_mels'] = 8
    config.model.hidden_size, config.model.num_heads = 16, 2
    config.model.encoder_layers = config.model.state_layers = 1
    config.model.phonator_layers = config.model.flow_layers = 1
    config.model.ffn_multiplier = 2
    config.model.dropout = config.model.drop_path_rate = 0.
    config.model.gradient_checkpointing = False
    config.training.waveform_samples, config.training.flow_endpoint_samples = wave, flow
    config.loss.waveform_start_step = config.loss.flow_endpoint_start_step = 0
    config.loss.waveform_warmup_steps = config.loss.flow_endpoint_warmup_steps = 1
    return config


class _AcousticProbe(nn.Module):
    """保留真实 Flow 全图和一个可微声源标量，无需加载正式声码器权重。"""
    def __init__(self, config):
        super().__init__()
        self.flow = ResidualFlow(config.model, config.audio['num_mels'])
        self.wave_source = nn.Linear(1, 1, bias=False)


def _fixture(config, batch_size=3):
    """不等长、右侧 padding、内部孔洞及只读前窗同时存在的完整句夹具。"""
    generator = torch.Generator().manual_seed(139)
    frames, bins, width = 211, config.audio['num_mels'], config.model.hidden_size
    lengths = (196, 157, 109)[:batch_size]
    frame = torch.arange(frames)[None, :] < torch.tensor(lengths)[:, None]
    if batch_size > 1:
        frame[0, 85:89] = False
    supervised = frame.clone()
    supervised[:, :9] = False
    audio = frame.clone()
    if batch_size > 1:
        audio[1, 117:121] = False
    visible = supervised & audio
    coarse = torch.randn(batch_size, frames, bins, generator=generator) * .1
    batch = {'frame_mask': frame, 'loss_frame_mask': supervised, 'audio_frame_mask': audio,
        'mel': torch.randn(batch_size, frames, bins, generator=generator) * .1 - 5,
        'state_target': torch.zeros(batch_size, frames, 32),
        'state_weight': torch.rand(batch_size, frames, 32, generator=generator),
        'f0': torch.full((batch_size, frames), 220.),
        'voiced': frame.clone(),
        'waveform': torch.randn(batch_size, frames * 512, generator=generator) * .025}
    # 未监督标签填 NaN 能检出错误读取；只读前窗仍通过完整 Flow 条件产生间接梯度。
    batch['mel'][~visible] = float('nan')
    output = {'mel': coarse, 'coarse_normalized_mel': coarse,
        'flow_hidden': torch.randn(batch_size, frames, width, generator=generator) * .2,
        'code': torch.randn(batch_size, frames, 32, generator=generator) * .1,
        'source_filter': torch.randn(batch_size, frames, 12, generator=generator) * .1,
        'f0': batch['f0'].clone(), 'voiced': frame.clone()}
    return output, batch


def _clone_output(output):
    """每条验证图独立拥有叶子张量，不能通过复用梯度掩盖批化断图。"""
    result = {name: value.detach().clone().requires_grad_(value.is_floating_point())
        for name, value in output.items() if name != 'mel'}
    result['mel'] = result['coarse_normalized_mel']
    return result


def render_acoustic_waveform(vocoder, source, parameters, mel, f0, voiced, mask, noise, *, phase):
    """可微且实际使用声源噪声/整句相位的轻量渲染，仅供本测试 golden。"""
    values = (mel.mean(-1) * .02 + parameters[..., 0].tanh() * .1 + f0 * 1.e-5
        + source.weight.sum() * parameters[..., 1] * .01)
    return (values.repeat_interleave(vocoder.generator.upp, 1) + noise[:, 0] * .002
        + phase[:, 0].sin().to(values.dtype) * .003)


def _light_waveform_objectives(predicted, target, *args, **kwargs):
    """只隔离损失缩放与归一；完整谱/声门目标另有真实损失对照。"""
    delta = predicted - target
    return {'wave_stft': delta.abs().mean(), 'wave_valley': delta.square().mean(),
        'wave_macro': predicted.abs().mean(), 'wave_macro_delta': delta.square().mean() * .5,
        'wave_hf_mod': delta.abs().mean() * .25}


def _serial_golden(model, output, batch, config, vocoder, step, *, rank, sample_sequence):
    """完整句八步积分一次供两个目标复用，各自使用配置数量的计划前缀。

    两种采样数可以不同，分母分别取实际的 K_wave / K_flow。每句先对
    有效帧求自身均值，再对样本求均值，避免长句或长中心窗改变样本权重。
    """
    if config.loss.waveform_gradient_mode != 'coupled':
        raise ValueError('v3仅允许coupled，禁止波形梯度封锁模式')
    wave_samples = _positive_samples(config.training.waveform_samples, 'waveform_samples')
    flow_samples = _positive_samples(config.training.flow_endpoint_samples, 'flow_endpoint_samples')
    ratio = ramp(step, config.loss.waveform_start_step, config.loss.waveform_warmup_steps)
    endpoint_ratio = ramp(step, config.loss.flow_endpoint_start_step, config.loss.flow_endpoint_warmup_steps)
    wave_enabled = config.loss.waveform > 0 and ratio > 0
    endpoint_enabled = config.loss.flow_endpoint > 0 and endpoint_ratio > 0
    if not wave_enabled and not endpoint_enabled:
        return {}, 0, 0
    count = max(wave_samples if wave_enabled else 0, flow_samples if endpoint_enabled else 0)
    visible_mask = audio_visible_mask(batch)
    plan = choose_windows(visible_mask, config, step, samples=count, rank=rank,
        sample_sequence=sample_sequence, phrase_mask=loss_frame_mask(batch))
    endpoint_losses, waveform_losses = [], {}
    for position, (index, start, end) in enumerate(plan):
        frames = int(torch.nonzero(batch['frame_mask'][index], as_tuple=False)[-1, 0]) + 1

        def row(value):
            # 只裁去完整句末尾的 padding，保留内部无效位置及所有有效上下文。
            return value[index:index + 1, :frames]

        coarse = row(output['coarse_normalized_mel'])
        hidden, code, mask = row(output['flow_hidden']), row(output['code']), row(batch['frame_mask'])
        supervised = row(visible_mask)
        # v3 旧首句不含原批索引偏移；扩展 K 按计划序号派生，不能套用 flash 的 index。
        # 每句噪声独立寻址；改变另一个损失的采样数不会推进本句噪声流。
        generator = torch.Generator(device=coarse.device).manual_seed(
            (config.training.seed + rank + 32452843 * sample_sequence + 1009 * step + 15485863 * position))
        noise = torch.randn(coarse.shape, device=coarse.device, dtype=coarse.dtype, generator=generator)
        endpoint = model.flow.endpoint(coarse, hidden, code, mask, noise, steps=config.model.flow_steps)
        endpoint_mel = endpoint.float() * config.model.mel_std + config.model.mel_mean
        if endpoint_enabled and position < flow_samples:
            target = torch.where(supervised[..., None], row(batch['mel']), endpoint_mel.detach())
            endpoint_losses.append(weighted_mean((endpoint_mel - target).abs(), supervised))
        if not wave_enabled or position >= wave_samples:
            continue
        # 声码器额外读取左右 32 帧上下文，只有中心的连续有效窗参与波形监督。
        first, last = window_context(visible_mask[index], start, end)
        mel = endpoint_mel[:, first:last]
        # 保留整句原始 F0，包括末端音频缺失后的谱面条件，避免最后一帧扫频被截断。
        full_f0 = output['f0'][index:index + 1].float()
        f0 = full_f0[:, first:last]
        visible = supervised[:, first:last]
        voiced = row(output['voiced'])[:, first:last] & visible
        parameters = row(output['source_filter'])[:, first:last].float()
        source_noise = torch.randn((1, 1, (last - first) * vocoder.generator.upp),
            device=mel.device, dtype=torch.float32, generator=generator)
        # 关闭 autocast 仅保证 FP32；不能使用 no_grad 或 detach 封锁 VJP。
        with torch.autocast(device_type=mel.device.type, enabled=False):
            audio = render_acoustic_waveform(vocoder, model.wave_source, parameters,
                mel.float(), f0, voiced, visible, source_noise,
                phase=vocoder.generator.source_phase(full_f0)[:, :,
                    first * vocoder.generator.upp:last * vocoder.generator.upp])
            hop = config.audio['hop_size']
            audio = audio[:, (start - first) * hop:(end - first) * hop]
            target = batch['waveform'][index:index + 1, start * hop:end * hop].float()
            losses = waveform_objectives(audio, target,
                batch['f0'][index:index + 1, start:end], batch['voiced'][index:index + 1, start:end],
                visible_mask[index:index + 1, start:end],
                sample_rate=config.audio['sample_rate'], hop=hop)
            # 接触商只使用当前句且有真实音频支持的逐轴权重，内部孔洞不补监督。
            physical = decode_state(batch['state_target'][index:index + 1, first:last])
            cq = physical['egg_contact_quotient']
            cq_weight = batch['state_weight'][index:index + 1, first:last,
                STATE_INDEX['egg_contact_quotient']] * visible
            losses['micro_contact'] = weighted_mean((parameters[..., 0].sigmoid() - cq).abs(), cq_weight)
        for name, value in losses.items():
            waveform_losses.setdefault(name, []).append(value)
    terms = {}
    if endpoint_losses:
        terms['flow_endpoint'] = torch.stack(endpoint_losses).mean() * config.loss.flow_endpoint * endpoint_ratio
    scales = {'wave_stft': config.loss.waveform_stft, 'wave_valley': config.loss.inter_harmonic_valley,
        'wave_macro': config.loss.waveform_macro, 'wave_macro_delta': config.loss.waveform_macro_difference,
        'wave_hf_mod': config.loss.glottal_modulation,
        # H.1 新项同样乘全局 waveform 与渐入系数，不写死默认权重。
        'lf_cycle_coherence': config.loss.lf_cycle_coherence, 'glottal_tilt': config.loss.glottal_tilt}
    for name, values in waveform_losses.items():
        scale = config.loss.glottal if name == 'micro_contact' else scales[name] * config.loss.waveform
        terms[name] = torch.stack(values).mean() * scale * ratio
    return terms, min(wave_samples, len(plan)) if wave_enabled else 0, len(endpoint_losses)


class _DistributedCoupledProbe(nn.Module):
    """包装 coupled 入口以触发真实 DDP 梯度平均，保留完整的八步 Flow。"""
    def __init__(self, model, config, vocoder, rank):
        super().__init__()
        self.model = model
        self.config, self.vocoder, self.rank = config, vocoder, rank

    def forward(self, output, batch):
        return coupled_waveform_objectives(self.model, output, batch, self.config,
            self.vocoder, 7, rank=self.rank, sample_sequence=4, distributed=True)


def _coupled_gloo_worker(rank, store_path, connection):
    """两个真实 CPU rank 通过管道返回结果；临时 FileStore 由父进程回收。"""
    torch.set_num_threads(1)
    try:
        with patch('torch.cuda._lazy_init', side_effect=AssertionError('CPU/Gloo 禁止初始化 CUDA')):
            torch.distributed.init_process_group('gloo', rank=rank, world_size=2,
                init_method=Path(store_path).resolve().as_uri(), timeout=timedelta(seconds=30))
            config = _config()
            torch.manual_seed(91)
            model = _AcousticProbe(config).cpu().train()
            reference = deepcopy(model)
            vocoder = SimpleNamespace(generator=SimpleNamespace(upp=512,
                source_phase=lambda f0: (f0.double() / 44100).repeat_interleave(512, 1)[:, None].cumsum(-1)))
            wrapped = torch.nn.parallel.DistributedDataParallel(
                _DistributedCoupledProbe(model, config, vocoder, rank),
                broadcast_buffers=False, find_unused_parameters=True)
            comparisons, failures = [], []
            with patch('training.waveform_training.render_acoustic_waveform', side_effect=render_acoustic_waveform), \
                    patch('training.waveform_training.waveform_objectives', side_effect=_light_waveform_objectives), \
                    patch.dict(_serial_golden.__globals__, {'waveform_objectives': _light_waveform_objectives}):
                # 两个 rank 的可用句数为 3/1；各目标分别统计实际选中数量。
                # 也覆盖只启用一个目标，不能借用另一目标的分母。
                for wave, flow in ((2, 2), (1, 3), (3, 1), (0, 2), (2, 0)):
                    config.training.waveform_samples = max(1, wave)
                    config.training.flow_endpoint_samples = max(1, flow)
                    config.loss.waveform = float(wave > 0)
                    config.loss.flow_endpoint = float(flow > 0)
                    model.zero_grad(set_to_none=True)
                    reference.zero_grad(set_to_none=True)
                    fixtures = [_fixture(config, size) for size in (3, 1)]
                    actual = wrapped(*fixtures[rank])
                    actual['total'].backward()
                    serial = [_serial_golden(reference, output, batch, config, vocoder, 7,
                        rank=source_rank, sample_sequence=4)
                        for source_rank, (output, batch) in enumerate(fixtures)]
                    expected = {}
                    for name in serial[0][0]:
                        slot = 2 if name == 'flow_endpoint' else 1
                        denominator = sum(item[slot] for item in serial)
                        expected[name] = sum(item[0][name] * item[slot] / denominator for item in serial)
                    expected['total'] = sum(expected.values())
                    expected['total'].backward()
                    # DDP 梯度已取 rank 均值；损失本身另取 rank 均值供审计。
                    for name, target in expected.items():
                        value = actual[name].detach().clone()
                        torch.distributed.all_reduce(value)
                        torch.testing.assert_close(value / 2, target.detach(), msg=name)
                    for (name, parameter), target in zip(model.named_parameters(), reference.parameters()):
                        if target.grad is None:
                            if parameter.grad is not None:
                                raise AssertionError('未参与目标的参数出现 DDP 梯度：' + name)
                        else:
                            torch.testing.assert_close(parameter.grad, target.grad, msg=name)
                    comparisons.append([wave, flow])
                config.training.waveform_samples = config.training.flow_endpoint_samples = 2
                config.loss.waveform = config.loss.flow_endpoint = 1.
                for scenario in ('no_window', 'waveform_failure'):
                    output, batch = _fixture(config, 1)
                    if rank == 1 and scenario == 'no_window':
                        batch['audio_frame_mask'].zero_()
                    objective = (patch('training.waveform_training.waveform_objectives',
                        side_effect=ValueError('injected waveform failure on rank 1'))
                        if rank == 1 and scenario == 'waveform_failure' else ExitStack())
                    with objective:
                        try:
                            coupled_waveform_objectives(model, output, batch, config, vocoder, 7,
                                rank=rank, sample_sequence=4, distributed=True)
                        except ValueError as error:
                            if '分布式失败' not in str(error):
                                raise
                            needle = '连续有效' if scenario == 'no_window' else 'injected waveform failure'
                            if needle not in str(error):
                                raise AssertionError('缺少远端失败原文：' + str(error))
                            if rank == 0 and error.__cause__ is not None:
                                raise AssertionError('正常 rank 不应冒认远端异常为本地异常')
                            failures.append(scenario)
                        else:
                            raise AssertionError('有 rank 失败但 coupled 没有同步退出')
                    # 验证两端均收到失败，且原 process group 仍可继续使用。
                    torch.distributed.barrier()
            connection.send({'passed': True, 'comparisons': comparisons, 'failures': failures})
    except BaseException:
        connection.send({'passed': False, 'error': traceback.format_exc()})
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        connection.close()


class AcousticSpeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.cuda_guard = patch('torch.cuda._lazy_init', side_effect=AssertionError('CPU 专项禁止初始化 CUDA'))
        cls.cuda_guard.start()
        cls.addClassCleanup(cls.cuda_guard.stop)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def tearDown(self):
        clear_hann_window_cache()

    def _evaluate(self, model, output, batch, config, *, serial=False, real_losses=False,
                  rank=1, sequence=4, global_counts=None):
        """比较同权重的独立图；记录原句噪声、补齐 mask、声源噪声和输入梯度。"""
        source_records = []
        fixture_render = render_acoustic_waveform
        vocoder = SimpleNamespace(generator=SimpleNamespace(upp=512,
            source_phase=lambda f0: (f0.double() / 44100).repeat_interleave(512, 1)[:, None].cumsum(-1)))

        def audited_render(*args, **kwargs):
            self.assertFalse(torch.is_autocast_enabled('cpu'))
            self.assertTrue(args[6].all())
            self.assertTrue(all(args[index].dtype == torch.float32 for index in (2, 3, 4, 7)))
            self.assertEqual(kwargs['phase'].dtype, torch.float64)
            source_records.append((args[7].detach().clone(), kwargs['phase'].detach().clone()))
            return fixture_render(*args, **kwargs)

        objective = waveform_objectives if real_losses else _light_waveform_objectives
        rng = torch.get_rng_state().clone()
        with ExitStack() as stack:
            stack.enter_context(patch('training.waveform_training.render_acoustic_waveform', side_effect=audited_render))
            stack.enter_context(patch('training.waveform_training.waveform_objectives', side_effect=objective))
            # golden 的全局函数单独绑定，避免复用生产批化实现或被其控制流污染。
            stack.enter_context(patch.dict(_serial_golden.__globals__,
                {'waveform_objectives': objective, 'render_acoustic_waveform': audited_render}))
            velocity = stack.enter_context(patch.object(model.flow, 'velocity', wraps=model.flow.velocity))
            endpoint = stack.enter_context(patch.object(model.flow, 'endpoint', wraps=model.flow.endpoint))
            if serial:
                terms, waves, flows = _serial_golden(model, output, batch, config, vocoder, 7,
                    rank=rank, sample_sequence=sequence)
                if global_counts is not None:
                    terms = {name: value * 2 * (flows if name == 'flow_endpoint' else waves)
                        / global_counts[1 if name == 'flow_endpoint' else 0]
                        for name, value in terms.items()}
                values = {'total': sum(terms.values(), output['mel'].sum() * 0), **terms}
            else:
                values = coupled_waveform_objectives(model, output, batch, config, vocoder, 7,
                    rank=rank, sample_sequence=sequence, distributed=global_counts is not None)
            calls = [(tuple(value.detach().clone() for value in call.args), call.kwargs.copy())
                for call in endpoint.call_args_list]
            # 只统计反向前的真实求值，checkpoint 的反向重算不计入前向次数。
            velocity_calls = velocity.call_count
            values['total'].backward()
        # 测试关闭 dropout/DropPath；局部采样和积分不应推进 CPU 全局 RNG。
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        gradients = {name: value.grad.detach().clone() for name, value in model.named_parameters()
            if value.grad is not None}
        gradients.update({'input.' + name: value.grad.detach().clone()
            for name, value in output.items() if name != 'mel' and value.grad is not None})
        return {name: value.detach() for name, value in values.items()}, gradients, calls, source_records, velocity_calls

    def _assert_equivalent(self, config, batch_size=3, *, real_losses=False, distributed=False):
        torch.manual_seed(91)
        serial_model = _AcousticProbe(config).cpu().train()
        batched_model = deepcopy(serial_model)
        output, batch = _fixture(config, batch_size)
        original = {name: value.clone() for name, value in batch.items()}
        wave_enabled = (config.loss.waveform > 0 and
            ramp(7, config.loss.waveform_start_step, config.loss.waveform_warmup_steps) > 0)
        flow_enabled = (config.loss.flow_endpoint > 0 and
            ramp(7, config.loss.flow_endpoint_start_step, config.loss.flow_endpoint_warmup_steps) > 0)
        requested = max(config.training.waveform_samples if wave_enabled else 0,
            config.training.flow_endpoint_samples if flow_enabled else 0)
        plan = choose_windows(audio_visible_mask(batch), config, 7, samples=requested,
            rank=1, sample_sequence=4, phrase_mask=loss_frame_mask(batch))
        local_waves = min(config.training.waveform_samples, len(plan)) if wave_enabled else 0
        local_flows = min(config.training.flow_endpoint_samples, len(plan)) if flow_enabled else 0
        global_counts = ((local_waves + 1 if wave_enabled else 0,
            local_flows + 4 if flow_enabled else 0) if distributed else None)
        expected = self._evaluate(serial_model, _clone_output(output), batch, config,
            serial=True, real_losses=real_losses, global_counts=global_counts)

        def all_reduce(counts):
            self.assertEqual(counts.dtype, torch.int64)
            self.assertEqual(counts.tolist(), [local_waves, local_flows, 0])
            counts.copy_(torch.tensor([*global_counts, 0]))

        with ExitStack() as stack:
            if distributed:
                stack.enter_context(patch('torch.distributed.is_initialized', return_value=True))
                stack.enter_context(patch('torch.distributed.get_world_size', return_value=2))
                reduce = stack.enter_context(patch('torch.distributed.all_reduce', side_effect=all_reduce))
            actual = self._evaluate(batched_model, _clone_output(output), batch, config,
                real_losses=real_losses, global_counts=global_counts)
            if distributed:
                reduce.assert_called_once()
        self.assertEqual(actual[0].keys(), expected[0].keys())
        for name in expected[0]:
            # 使用项目既有 torch.testing 默认 FP32 容差，不放宽阈值掩盖差异。
            torch.testing.assert_close(actual[0][name], expected[0][name], msg=name)
        self.assertEqual(actual[1].keys(), expected[1].keys())
        for name in expected[1]:
            self.assertTrue(torch.isfinite(actual[1][name]).all(), name)
            torch.testing.assert_close(actual[1][name], expected[1][name], msg=name)
        self.assertEqual(len(actual[2]), 1)
        self.assertEqual(len(expected[2]), len(plan))
        args, kwargs = actual[2][0]
        self.assertEqual(kwargs['steps'], 8)
        self.assertEqual(actual[4], 16)
        self.assertEqual(expected[4], 16 * len(plan))
        self.assertEqual(args[0].shape[0], len(plan))
        for position, ((index, _, _), (row_args, _)) in enumerate(zip(plan, expected[2])):
            length = row_args[0].shape[1]
            for field in range(5):
                torch.testing.assert_close(args[field][position:position + 1, :length],
                    row_args[field], rtol=0, atol=0)
                self.assertTrue((args[field][position:position + 1, length:] == 0).all())
            # 前窗进入 attention/ODE，内部孔洞保留原位置；不压缩或截断到中心窗。
            torch.testing.assert_close(args[3][position, :length], batch['frame_mask'][index, :length])
            self.assertTrue(args[3][position, :9].all())
        self.assertEqual(len(actual[3]), local_waves)
        for observed, wanted in zip(actual[3], expected[3]):
            for left, right in zip(observed, wanted):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
        for name in batch:
            torch.testing.assert_close(batch[name], original[name], rtol=0, atol=0, equal_nan=True)
        # 微观参数只直接监督真实音频目标，不对前窗和内部缺失位置补标签。
        if wave_enabled:
            self.assertEqual(actual[1]['input.source_filter'][:, :9].abs().sum().item(), 0.)
        else:
            self.assertNotIn('input.source_filter', actual[1])
        self.assertGreater(actual[1]['flow.output.weight'].abs().sum().item(), 0.)
        self.assertGreater(actual[1]['input.coarse_normalized_mel'].abs().sum().item(), 0.)
        return actual, expected

    def test_batched_vs_serial_losses_gradients_noise_b1_and_unequal_k(self):
        for batch_size, wave, flow in ((1, 1, 1), (1, 4, 3), (3, 1, 2), (3, 2, 1),
                (3, 2, 3), (3, 3, 2), (3, 8, 8)):
            with self.subTest(batch_size=batch_size, wave=wave, flow=flow):
                self._assert_equivalent(_config(wave, flow), batch_size)

    def test_real_waveform_losses_and_gradient_checkpointed_heun_match_serial(self):
        config = _config(2, 3)
        config.model.gradient_checkpointing = True
        # 非默认且不相等的系数能检出新项互换、漏乘总权重或硬编码默认值。
        config.loss.waveform = .7
        config.loss.lf_cycle_coherence, config.loss.glottal_tilt = .13, .07
        actual, _ = self._assert_equivalent(config, real_losses=True)
        for name in ('lf_cycle_coherence', 'glottal_tilt'):
            self.assertIn(name, actual[0])

    def test_ddp_uses_separate_global_phrase_denominators_for_losses_and_gradients(self):
        for wave, flow in ((1, 3), (3, 2), (8, 8)):
            with self.subTest(wave=wave, flow=flow):
                self._assert_equivalent(_config(wave, flow), distributed=True)

    def test_ddp_local_failure_joins_collective_and_reports_failure_on_all_ranks(self):
        config = _config()
        output, batch = _fixture(config, 1)
        batch['audio_frame_mask'].zero_()
        counts_seen = []
        def reduce(counts):
            counts_seen.append(counts.tolist())
        def gather(messages, local):
            self.assertIn('连续有效', local)
            messages[:] = [local, None]
        with (patch('torch.distributed.is_initialized', return_value=True),
                patch('torch.distributed.get_world_size', return_value=2),
                patch('torch.distributed.all_reduce', side_effect=reduce),
                patch('torch.distributed.all_gather_object', side_effect=gather),
                self.assertRaisesRegex(ValueError, '分布式失败')):
            coupled_waveform_objectives(None, output, batch, config, None, 7, distributed=True)
        self.assertEqual(counts_seen, [[0, 0, 1]])

    def test_one_enabled_objective_keeps_its_own_counts_and_gradient_graph(self):
        for disabled, warmup in (('waveform', False), ('flow_endpoint', False),
                ('waveform', True), ('flow_endpoint', True)):
            with self.subTest(disabled=disabled, warmup=warmup):
                config = _config(3, 2)
                if warmup:
                    setattr(config.loss, disabled + '_start_step', 100)
                else:
                    setattr(config.loss, disabled, 0.)
                self._assert_equivalent(config, distributed=True)

    def test_plan_prefix_keeps_flow_and_source_noise_independent_of_k_rank_and_microbatch(self):
        torch.manual_seed(91)
        model = _AcousticProbe(_config()).cpu().train()
        output, batch = _fixture(_config())
        records = []
        for wave, flow, rank, sequence in ((1, 1, 1, 4), (2, 3, 1, 4),
                (3, 2, 1, 4), (1, 1, 0, 0), (1, 1, 2, 9)):
            config = _config(wave, flow)
            observed = self._evaluate(deepcopy(model), _clone_output(output), batch, config,
                rank=rank, sequence=sequence)
            plan = choose_windows(audio_visible_mask(batch), config, 7, samples=max(wave, flow),
                rank=rank, sample_sequence=sequence, phrase_mask=loss_frame_mask(batch))
            records.append((observed, plan))
        first_noise = records[0][0][2][0][0][4][0]
        first_length = first_noise.shape[0]
        for observed, plan in records[1:3]:
            self.assertEqual(plan[:1], records[0][1])
            torch.testing.assert_close(observed[2][0][0][4][0, :first_length], first_noise, rtol=0, atol=0)
            torch.testing.assert_close(observed[3][0][0], records[0][0][3][0][0], rtol=0, atol=0)
        for observed, _ in records[3:]:
            self.assertFalse(torch.equal(observed[2][0][0][4][0], first_noise))

    def test_ddp_remote_error_reaches_rank_with_successful_local_objectives(self):
        output, batch = _fixture(_config(), 1)
        def reduce(counts):
            self.assertEqual(counts.tolist(), [0, 1, 0])
            counts.copy_(torch.tensor([2, 3, 1]))
        def gather(messages, local):
            self.assertIsNone(local)
            messages[:] = [None, 'remote endpoint failure']
        with patch('training.waveform_training._local_coupled_objectives',
                return_value=({'flow_endpoint': output['mel'].sum()}, 0, 1)), \
                patch('torch.distributed.is_initialized', return_value=True), \
                patch('torch.distributed.get_world_size', return_value=2), \
                patch('torch.distributed.all_reduce', side_effect=reduce), \
                patch('torch.distributed.all_gather_object', side_effect=gather), \
                self.assertRaisesRegex(ValueError, 'remote endpoint failure') as caught:
            coupled_waveform_objectives(None, output, batch, _config(), None, 7, distributed=True)
        self.assertIsNone(caught.exception.__cause__)

    @unittest.skipUnless(torch.distributed.is_available() and torch.distributed.is_gloo_available(),
        '此 PyTorch 未编译 CPU/Gloo 后端')
    def test_real_cpu_gloo_global_means_gradients_and_remote_failures(self):
        # 只在 test 内创建短命 FileStore，不读取原资产或启动训练器。
        with tempfile.TemporaryDirectory(prefix='test_speed_ddp_', dir='test') as folder:
            context = mp.get_context('spawn')
            connections, processes = [], []
            try:
                for rank in range(2):
                    receive, send = context.Pipe(duplex=False)
                    process = context.Process(target=_coupled_gloo_worker,
                        args=(rank, str(Path(folder) / 'gloo_store'), send))
                    process.start()
                    send.close()
                    connections.append(receive)
                    processes.append(process)
                deadline = time.monotonic() + 90
                while any(process.is_alive() for process in processes) and time.monotonic() < deadline:
                    for process in processes:
                        process.join(timeout=.1)
                self.assertFalse(any(process.is_alive() for process in processes), 'CPU/Gloo coupled collective 挂起')
                for rank, (process, receive) in enumerate(zip(processes, connections)):
                    self.assertTrue(receive.poll(), f'rank {rank} 未返回检查结果')
                    report = receive.recv()
                    self.assertTrue(report['passed'], report.get('error'))
                    self.assertEqual(process.exitcode, 0, report)
                    self.assertEqual(report['comparisons'], [[2, 2], [1, 3], [3, 1], [0, 2], [2, 0]])
                    self.assertEqual(report['failures'], ['no_window', 'waveform_failure'])
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=5)
                    process.close()
                for receive in connections:
                    receive.close()

    def test_disabled_objectives_do_not_sample_or_run_endpoint(self):
        config = _config()
        config.loss.waveform = config.loss.flow_endpoint = 0.
        output, batch = _fixture(config, 1)
        with patch('training.waveform_training.choose_windows', side_effect=AssertionError('不应采样')):
            values = coupled_waveform_objectives(None, _clone_output(output), batch, config, None, 7)
        self.assertEqual(set(values), {'total'})
        self.assertEqual(values['total'].item(), 0.)
        values['total'].backward()

    def test_three_rank_phrase_means_and_gradients_with_one_or_both_losses_enabled(self):
        """以逐句真值独立计算三 rank 总均值，避免只证明两 rank 的缩放巧合。"""
        wave_groups = ((.25, 1.25, 2.25), (.5,), (.75, 1.75))
        flow_groups = ((.4,), (.6, 1.6, 2.6, 3.6), (.8, 1.8))
        world = 3
        for wave_enabled, flow_enabled in ((True, True), (True, False), (False, True)):
            with self.subTest(wave=wave_enabled, flow=flow_enabled):
                global_wave = sum(map(len, wave_groups)) if wave_enabled else 0
                global_flow = sum(map(len, flow_groups)) if flow_enabled else 0
                averaged = {}
                config = _config(4, 4)
                config.loss.waveform = float(wave_enabled)
                config.loss.flow_endpoint = float(flow_enabled)
                for rank in range(world):
                    wave = torch.tensor(wave_groups[rank], dtype=torch.float64, device='cpu', requires_grad=True)
                    flow = torch.tensor(flow_groups[rank], dtype=torch.float64, device='cpu', requires_grad=True)
                    mel = torch.zeros(1, dtype=torch.float64, device='cpu', requires_grad=True)
                    local_wave = len(wave) if wave_enabled else 0
                    local_flow = len(flow) if flow_enabled else 0
                    terms = {}
                    if wave_enabled:
                        terms.update(wave_stft=wave.mean() * 2., micro_contact=wave.mean() * .5)
                    if flow_enabled:
                        terms['flow_endpoint'] = flow.mean() * 3.

                    def reduce(counts):
                        self.assertEqual(counts.dtype, torch.int64)
                        self.assertEqual(counts.tolist(), [local_wave, local_flow, 0])
                        counts.copy_(counts.new_tensor([global_wave, global_flow, 0]))

                    with (patch('training.waveform_training._local_coupled_objectives',
                            return_value=(terms, local_wave, local_flow)),
                            patch('torch.distributed.is_initialized', return_value=True),
                            patch('torch.distributed.get_world_size', return_value=world),
                            patch('torch.distributed.all_reduce', side_effect=reduce) as collective,
                            patch('torch.distributed.all_gather_object') as gather):
                        actual = coupled_waveform_objectives(None, {'mel': mel}, {}, config, None, 7,
                            rank=rank, distributed=True)
                    collective.assert_called_once()
                    gather.assert_not_called()
                    self.assertEqual(set(actual), {'total', *terms})
                    # 除以 world 模拟 DDP 最后的梯度平均，每个句子的梯度必须相等。
                    (actual['total'] / world).backward()
                    for values, enabled, coefficient, denominator in (
                            (wave, wave_enabled, 2.5, global_wave),
                            (flow, flow_enabled, 3., global_flow)):
                        if enabled:
                            torch.testing.assert_close(values.grad,
                                torch.full_like(values, coefficient / denominator))
                        else:
                            self.assertIsNone(values.grad)
                    for name, value in actual.items():
                        averaged[name] = averaged.get(name, 0.) + value.detach().item() / world
                expected = {}
                if wave_enabled:
                    mean = sum(map(sum, wave_groups)) / global_wave
                    expected.update(wave_stft=mean * 2., micro_contact=mean * .5)
                if flow_enabled:
                    expected['flow_endpoint'] = sum(map(sum, flow_groups)) / global_flow * 3.
                expected['total'] = sum(expected.values())
                for name, value in expected.items():
                    self.assertAlmostEqual(averaged[name], value, places=12, msg=name)

    def test_disabled_ddp_objectives_still_join_counts_and_propagate_remote_error(self):
        """全关闭或尚未渐入仍须进入同一 collective，不能漏接别的 rank 的异常。"""
        for warmup in (False, True):
            for remote_failure in (False, True):
                with self.subTest(warmup=warmup, remote_failure=remote_failure):
                    config = _config()
                    if warmup:
                        config.loss.waveform_start_step = config.loss.flow_endpoint_start_step = 100
                    else:
                        config.loss.waveform = config.loss.flow_endpoint = 0.
                    mel = torch.zeros(1, device='cpu', requires_grad=True)

                    def reduce(counts):
                        self.assertEqual(counts.tolist(), [0, 0, 0])
                        counts.copy_(counts.new_tensor([0, 0, int(remote_failure)]))

                    def gather(messages, local):
                        self.assertIsNone(local)
                        messages[:] = [None, 'remote disabled-stage failure']

                    with (patch('torch.distributed.is_initialized', return_value=True),
                            patch('torch.distributed.get_world_size', return_value=2),
                            patch('torch.distributed.all_reduce', side_effect=reduce) as collective,
                            patch('torch.distributed.all_gather_object', side_effect=gather) as messages,
                            patch('training.waveform_training.choose_windows',
                                side_effect=AssertionError('关闭目标不能抽窗'))):
                        # 刻意不提供任何波形、mask、模型或声码器资源。
                        if remote_failure:
                            with self.assertRaisesRegex(ValueError, 'remote disabled-stage failure') as caught:
                                coupled_waveform_objectives(None, {'mel': mel}, {}, config, None, 7,
                                    distributed=True)
                            self.assertIsNone(caught.exception.__cause__)
                            messages.assert_called_once()
                        else:
                            actual = coupled_waveform_objectives(None, {'mel': mel}, {}, config, None, 7,
                                distributed=True)
                            self.assertEqual(set(actual), {'total'})
                            self.assertEqual(actual['total'].item(), 0.)
                            actual['total'].backward()
                            torch.testing.assert_close(mel.grad, torch.zeros_like(mel))
                            messages.assert_not_called()
                        collective.assert_called_once()

    def test_rank_zero_validation_keeps_collectives_local_and_preserves_original_errors(self):
        """process group 存在时，非分布式验证也不能误入训练用的全局归一。"""
        for error in (None, ValueError('local window failure'), FloatingPointError('local renderer failure')):
            with self.subTest(error=repr(error)):
                mel = torch.zeros(1, device='cpu', requires_grad=True)
                with (patch('training.waveform_training._local_coupled_objectives', side_effect=error,
                        return_value=({'flow_endpoint': mel.sum() + 2.}, 0, 1)),
                        patch('torch.distributed.is_initialized', return_value=True) as initialized,
                        patch('torch.distributed.all_reduce') as collective,
                        patch('torch.distributed.all_gather_object') as gather):
                    if error is not None:
                        with self.assertRaises(type(error)) as caught:
                            coupled_waveform_objectives(None, {'mel': mel}, {}, _config(), None, 7,
                                distributed=False)
                        self.assertIs(caught.exception, error)
                    else:
                        actual = coupled_waveform_objectives(None, {'mel': mel}, {}, _config(), None, 7,
                            distributed=False)
                        self.assertEqual(actual['total'].item(), 2.)
                        actual['total'].backward()
                        torch.testing.assert_close(mel.grad, torch.ones_like(mel))
                initialized.assert_not_called()
                collective.assert_not_called()
                gather.assert_not_called()

    def test_endpoint_only_needs_no_vocoder_or_waveform_targets(self):
        """单独启用终点时，不读取声源、声码器及只供波形目标使用的标签。"""
        for warmup in (False, True):
            with self.subTest(warmup=warmup):
                config = _config(1, 3)
                if warmup:
                    config.loss.waveform_start_step = 100
                else:
                    config.loss.waveform = 0.
                original, batch = _fixture(config, 1)
                output = _clone_output(original)
                for name in ('waveform', 'f0', 'voiced', 'state_target', 'state_weight'):
                    del batch[name]
                for name in ('f0', 'voiced', 'source_filter'):
                    del output[name]
                # 此处仅隔离编排分支；真实八步积分/VJP 由前面的逐句 golden 检查。
                model = SimpleNamespace(flow=SimpleNamespace(endpoint=lambda coarse, *args, **kwargs: coarse))
                with (patch.object(model.flow, 'endpoint', wraps=model.flow.endpoint) as endpoint,
                        patch('training.waveform_training.render_acoustic_waveform',
                            side_effect=AssertionError('终点目标不能调用声码器')),
                        patch('training.waveform_training.waveform_objectives',
                            side_effect=AssertionError('终点目标不能读取波形标签'))):
                    actual = coupled_waveform_objectives(model, output, batch, config, None, 7)
                self.assertEqual(set(actual), {'total', 'flow_endpoint'})
                endpoint.assert_called_once()
                self.assertEqual(endpoint.call_args.kwargs['steps'], 8)
                visible = audio_visible_mask(batch)
                predicted = output['coarse_normalized_mel'].detach() * config.model.mel_std + config.model.mel_mean
                target = torch.where(visible[..., None], batch['mel'], predicted)
                expected = weighted_mean((predicted - target).abs(), visible) * config.loss.flow_endpoint
                torch.testing.assert_close(actual['flow_endpoint'], expected)
                actual['total'].backward()
                gradient = output['coarse_normalized_mel'].grad
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum().item(), 0.)
                torch.testing.assert_close(gradient[~visible], torch.zeros_like(gradient[~visible]))

    def test_distributed_objectives_require_an_initialized_process_group(self):
        """错误的 DDP 接入应直接报错，不把本地均值伪装成全局均值。"""
        with (patch('training.waveform_training._local_coupled_objectives', return_value=({}, 0, 0)),
                patch('torch.distributed.is_initialized', return_value=False),
                patch('torch.distributed.all_reduce') as collective,
                patch('torch.distributed.all_gather_object') as gather,
                self.assertRaisesRegex(RuntimeError, '已初始化 process group')):
            coupled_waveform_objectives(None, {'mel': torch.zeros(1, device='cpu')}, {}, _config(), None, 7,
                distributed=True)
        collective.assert_not_called()
        gather.assert_not_called()

    def test_clearing_hann_cache_before_backward_preserves_vjp(self):
        """释放窗表缓存不能破坏已经构建但尚未反向的训练图。"""
        clear_hann_window_cache()
        waveform = torch.linspace(-.7, .9, 128, device='cpu').reshape(1, -1).requires_grad_()
        reference = waveform.detach().clone().requires_grad_()
        actual = _spectrum(waveform, 32, 8)
        clear_hann_window_cache()
        self.assertEqual(_hann_window.cache_info().currsize, 0)
        expected = torch.stft(F.pad(reference, (16, 16)), 32, 8,
            window=torch.hann_window(32, device=reference.device, dtype=reference.dtype),
            center=False, return_complex=True).abs().clamp_min(1.e-7).transpose(1, 2)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(waveform.grad, reference.grad, rtol=0, atol=0)

    def test_hann_cache_reuses_by_size_device_dtype_and_preserves_spectrum_and_vjp(self):
        clear_hann_window_cache()
        waveform = torch.randn(1, 512, requires_grad=True)
        expected_input = waveform.detach().clone().requires_grad_()
        with patch('torch.hann_window', wraps=torch.hann_window) as create:
            first = _spectrum(waveform, 64, 16)
            _spectrum(waveform, 64, 16)
            _spectrum(waveform, 128, 32)
            _spectrum(waveform.double(), 64, 16)
            self.assertEqual(create.call_count, 3)
        # 该式独立保留旧 float32 窗和 STFT 次序，验证缓存只减少分配。
        expected = torch.stft(F.pad(expected_input, (32, 32)), 64, 16,
            window=torch.hann_window(64), center=False, return_complex=True).abs().clamp_min(1.e-7).transpose(1, 2)
        torch.testing.assert_close(first, expected, rtol=0, atol=0)
        first.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(waveform.grad, expected_input.grad, rtol=0, atol=0)
        self.assertEqual(_hann_window(64, waveform.device, waveform.dtype).dtype, torch.float32)
        self.assertEqual(_hann_window(64, waveform.device, torch.float64).dtype, torch.float64)

    def test_hann_cache_is_bounded_releasable_and_inference_then_training_is_safe(self):
        clear_hann_window_cache()
        with torch.inference_mode():
            _spectrum(torch.ones(1, 128), 32, 8)
        window = _hann_window(32, torch.device('cpu'), torch.float32)
        self.assertFalse(torch.is_inference(window))
        reference = weakref.ref(window)
        del window
        waveform = torch.randn(1, 128, requires_grad=True)
        _spectrum(waveform, 32, 8).sum().backward()
        self.assertTrue(torch.isfinite(waveform.grad).all())
        for size in range(34, 106, 2):
            _hann_window(size, torch.device('cpu'), torch.float32)
        self.assertEqual(_hann_window.cache_info().currsize, 32)
        # 原弱引用可能已被 LRU 淘汰，另追踪一个仍在缓存内的窗以验证主动释放。
        retained = weakref.ref(_hann_window(104, torch.device('cpu'), torch.float32))
        self.assertIsNotNone(retained())
        clear_hann_window_cache()
        gc.collect()
        self.assertEqual(_hann_window.cache_info().currsize, 0)
        self.assertIsNone(reference())
        self.assertIsNone(retained())


class _OptimizerProbe(nn.Module):
    """内部矩阵、归一化、嵌入、输出头及冻结参数共同验证精确分流。"""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(5, 4)
        self.hidden = nn.Linear(4, 4)
        self.norm = nn.LayerNorm(4)
        self.head = AdamWLinear(4, 2)
        self.frozen = nn.Linear(4, 4).requires_grad_(False)

    def forward(self):
        return self.head(self.norm(self.hidden(self.embedding(torch.tensor([[1, 3]]))))).square().mean()


class FusedOptimizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.cuda_guard = patch('torch.cuda._lazy_init', side_effect=AssertionError('CPU 专项禁止初始化 CUDA'))
        cls.cuda_guard.start()
        cls.addClassCleanup(cls.cuda_guard.stop)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_requested_fused_cpu_fallback_matches_updates_routing_and_strict_resume(self):
        for optimizer_cls in ('AdamW', MUON_CLASS):
            with (self.subTest(optimizer_cls=optimizer_cls),
                    patch('torch.cuda._lazy_init', side_effect=AssertionError('CPU 测试禁止初始化 CUDA'))):
                torch.manual_seed(23)
                model = _OptimizerProbe()
                plain_model, restored_model = deepcopy(model), deepcopy(model)
                config = {'optimizer_cls': optimizer_cls, 'adamw_args': {'fused': True},
                    'muon_args': {'ns_steps': 2}}
                optimizer = build_optimizer(model, config)
                plain_config = deepcopy(config)
                plain_config['adamw_args']['fused'] = False
                plain = build_optimizer(plain_model, plain_config)
                self.assertTrue(config['adamw_args']['fused'])
                children = getattr(optimizer, 'optimizers', [optimizer])
                self.assertTrue(all(group['fused'] is False for child in children
                    if isinstance(child, torch.optim.AdamW) for group in child.param_groups))
                self.assertEqual(optimizer_routing_report(model, optimizer),
                    optimizer_routing_report(plain_model, plain))
                for candidate, candidate_optimizer in ((model, optimizer), (plain_model, plain)):
                    candidate().backward()
                    candidate_optimizer.step()
                    candidate_optimizer.zero_grad()
                restored_model.load_state_dict(model.state_dict())
                restored = build_optimizer(restored_model, config)
                saved = deepcopy(optimizer.state_dict())
                named = [(name, parameter) for name, parameter in restored_model.named_parameters()
                    if parameter.requires_grad]
                validate_optimizer_state(saved, restored, named, 1)
                for candidate, candidate_optimizer in ((model, optimizer), (plain_model, plain),
                        (restored_model, restored)):
                    candidate().backward()
                    candidate_optimizer.step()
                for (name, parameter), expected, resumed in zip(model.named_parameters(),
                        plain_model.parameters(), restored_model.parameters()):
                    torch.testing.assert_close(parameter, expected, rtol=0, atol=0, msg=name)
                    torch.testing.assert_close(parameter, resumed, rtol=0, atol=0, msg=name)
                # fused 字段仍属于严格恢复合同，不通过放宽 validator 偷渡后端变化。
                broken = deepcopy(saved)
                child_state = broken.get('optimizers', [broken])[-1]
                child_state['param_groups'][0]['fused'] = True
                clean = build_optimizer(restored_model, config)
                with self.assertRaisesRegex(CheckpointError, 'fused'):
                    validate_optimizer_state(broken, clean, named, 1)

    def test_backend_selection_enables_cuda_only_without_initializing_any_accelerator(self):
        requested = {'fused': True, 'foreach': False, 'weight_decay': .07}
        def parameter(device):
            return SimpleNamespace(device=torch.device(device))
        with patch('torch.cuda._lazy_init', side_effect=AssertionError('不应初始化 CUDA')):
            for devices, expected in ((['cuda:0'], True), (['cuda:0', 'cuda:0'], True),
                    (['cpu'], False), (['meta'], False), (['cuda:0', 'cpu'], False)):
                with self.subTest(devices=devices):
                    actual = adamw_args_for_device([parameter(device) for device in devices], requested)
                    self.assertEqual(actual, {**requested, 'fused': expected})
            self.assertTrue(requested['fused'])
            with self.assertRaisesRegex(ValueError, '不能同时'):
                adamw_args_for_device([parameter('cpu')], {'fused': True, 'foreach': True})
        for optimizer_cls in ('AdamW', MUON_CLASS):
            with self.assertRaisesRegex(ValueError, '不能同时'):
                build_optimizer(_OptimizerProbe(), {'optimizer_cls': optimizer_cls,
                    'adamw_args': {'fused': True, 'foreach': True}})


if __name__ == '__main__':
    unittest.main()
