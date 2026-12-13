"""多样本完整句八步终点与冻结 PC-NSF VJP 门禁。

普通 unittest 固定使用小模型 CPU；只有主代理显式调用 --formal-cuda 才构造
384d 正式 BF16 大模型并签发独立回执，普通测试绝不自行占用 GPU。
"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch

# 直接以 test/脚本名执行时同样从显式工作根导入项目，禁止切换工作目录。
sys.path.insert(0, str(Path('.').resolve()))

from basics.config import Config, load_config
from basics.contract import STATE_FIELDS, encode_state
from modules.neural.split import AcousticSinger
from modules.neural.acoustic_waveform import FrozenVocoder, render_acoustic_waveform
from training.waveform_training import coupled_waveform_objectives, choose_window, choose_windows, audio_visible_mask, window_context, sampling_seed


def example(config, device='cpu', frames=48, batch_size=1):
    """生成真实声码器时基的内部随机夹具，支持多句且所有张量保持 [B,T,...]。"""
    hop = config.audio['hop_size']
    phone = torch.tensor([[1, 2, 3, 4]], device=device).repeat(batch_size, 1)
    index = torch.arange(frames, device=device)[None, :].repeat(batch_size, 1)
    batch = {'tokens': phone, 'mel2ph': (index * 4 // frames + 1).long(),
        'speaker_id': torch.zeros(batch_size, device=device, dtype=torch.long),
        'language_id': torch.zeros(batch_size, device=device, dtype=torch.long),
        'frame_mask': torch.ones((batch_size, frames), device=device, dtype=torch.bool),
        'note_midi': torch.full((batch_size, frames), 57., device=device),
        'note_rest': torch.zeros((batch_size, frames), device=device, dtype=torch.bool),
        'note_phase': index.float() / frames, 'phone_phase': (index.float() * 4 / frames) % 1,
        'note_duration': torch.full((batch_size, frames), frames * hop / config.audio['sample_rate'], device=device),
        'f0': torch.full((batch_size, frames), 220., device=device),
        'voiced': torch.ones((batch_size, frames), device=device, dtype=torch.bool)}
    physical = {field.name: torch.full((batch_size, frames), field.neutral, device=device)
        for field in STATE_FIELDS}
    physical.update(f0=batch['f0'], voiced=batch['voiced'].float())
    state = encode_state(physical, batch['frame_mask'])
    batch.update(state=state, state_target=state.clone(), state_weight=torch.ones_like(state),
        mel=torch.randn(batch_size, frames, config.audio['num_mels'], device=device) * .1 - 5,
        waveform=torch.randn(batch_size, frames * hop, device=device) * .025)
    return batch


def enabled_config():
    """只提前启用损失日程；不改变正式八步积分和冻结声码器合同。"""
    config = Config(task='acoustic')
    config.training.waveform_samples = config.training.flow_endpoint_samples = 2
    config.loss.waveform_start_step = config.loss.flow_endpoint_start_step = 0
    config.loss.waveform_warmup_steps = config.loss.flow_endpoint_warmup_steps = 1
    return config


class CoupledEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def _assert_endpoint_batch(self, call, output, batch, config, plan, *, step, upsampling,
                               rank=0, sample_sequence=0):
        """独立核验完整句补齐与逐句随机流，返回各句应有的下一段声源噪声。

        不调用生产补齐函数或 sampling_seed，直接从原始时轴和种子公式构造真值；
        每句先抽原长 Flow 噪声再抽声源噪声，能检出按最长句抽样后错误裁短。
        """
        args, kwargs = call
        self.assertEqual(len(args), 5)
        self.assertEqual(kwargs, {'steps': 8})
        self.assertTrue(plan)
        lengths = [int(torch.nonzero(batch['frame_mask'][index], as_tuple=False)[-1, 0]) + 1
            for index, _, _ in plan]
        maximum = max(lengths)
        sources = (output['coarse_normalized_mel'], output['flow_hidden'],
            output['code'], batch['frame_mask'])
        for observed, source in zip(args[:4], sources):
            self.assertEqual(observed.shape, (len(plan), maximum, *source.shape[2:]))
            self.assertEqual(observed.dtype, source.dtype)
            for position, ((index, _, _), frames) in enumerate(zip(plan, lengths)):
                torch.testing.assert_close(observed[position:position + 1, :frames],
                    source[index:index + 1, :frames], rtol=0, atol=0)
                self.assertEqual(observed[position:position + 1, frames:].count_nonzero().item(), 0)
        self.assertEqual(args[4].shape, args[0].shape)
        self.assertEqual(args[4].dtype, args[0].dtype)
        visible = audio_visible_mask(batch)
        source_noises = []
        for position, ((index, start, end), frames) in enumerate(zip(plan, lengths)):
            # flash 按原始句索引寻址，不能误用计划位置或同一个全局生成器。
            seed = (config.training.seed + rank + 32452843 * sample_sequence
                + 1009 * step + 15485863 * index)
            generator = torch.Generator(device=args[0].device).manual_seed(seed)
            expected = torch.randn((1, frames, args[0].shape[-1]), device=args[0].device,
                dtype=args[0].dtype, generator=generator)
            torch.testing.assert_close(args[4][position:position + 1, :frames], expected, rtol=0, atol=0)
            self.assertEqual(args[4][position:position + 1, frames:].count_nonzero().item(), 0)
            first, last = window_context(visible[index], start, end)
            source_noises.append(torch.randn((1, 1, (last - first) * upsampling),
                device=args[0].device, dtype=torch.float32, generator=generator))
        # 独立重建之外显式防止整批广播同一条句噪声；不依赖两句长度恰好相等。
        for left in range(len(plan)):
            for right in range(left + 1, len(plan)):
                overlap = min(lengths[left], lengths[right])
                self.assertFalse(torch.equal(args[4][left, :overlap], args[4][right, :overlap]))
        return lengths, source_noises

    def test_window_is_valid_deterministic_and_within_spec(self):
        config = enabled_config()
        batch = example(config, frames=175)
        batch['frame_mask'][:, 80:84] = False
        first = choose_window(batch['frame_mask'], config, 19)
        self.assertEqual(first, choose_window(batch['frame_mask'], config, 19))
        index, start, end = first
        self.assertTrue(batch['frame_mask'][index, start:end].all())
        self.assertGreaterEqual((end - start) * 512 / 44100, .5)
        self.assertLessEqual((end - start) * 512 / 44100, 1.)

    def test_without_replacement_counts_phrases_and_clips_to_available(self):
        config = enabled_config()
        mask = torch.zeros(4, 260, dtype=torch.bool)
        mask[0, :100] = True
        mask[0, 130:250] = True  # 同一句的两个长区间仍只占一个候选。
        mask[2, 5:80] = True
        mask[3, ::2] = True  # 总有效帧很多，但没有连续 0.5 秒窗。
        before = torch.get_rng_state().clone()
        for samples in (1, 2, 48):
            plan = choose_windows(mask, config, 29, samples=samples, rank=1)
            self.assertEqual(len(plan), min(samples, 2))
            self.assertEqual(len({index for index, _, _ in plan}), len(plan))
            self.assertEqual(plan, choose_windows(mask, config, 29, samples=samples, rank=1))
            for index, start, end in plan:
                self.assertIn(index, (0, 2))
                self.assertTrue(mask[index, start:end].all())
                self.assertGreaterEqual((end - start) * 512 / 44100, .5)
                self.assertLessEqual((end - start) * 512 / 44100, 1.)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(choose_windows(mask, config, 29, samples=1, rank=1),
            choose_windows(mask, config, 29, samples=48, rank=1)[:1])
        self.assertEqual(len(choose_windows(mask[:1], config, 0, samples=2)), 1)

    def test_seed_step_and_rank_address_plan_without_global_rng(self):
        config = enabled_config()
        mask = torch.ones(12, 120, dtype=torch.bool)
        expected = choose_windows(mask, config, 19, samples=2, rank=0)
        for _ in range(3):
            torch.rand(200)
            self.assertEqual(expected, choose_windows(mask, config, 19, samples=2, rank=0))
        self.assertNotEqual(expected, choose_windows(mask, config, 20, samples=2, rank=0))
        self.assertNotEqual(expected, choose_windows(mask, config, 19, samples=2, rank=1))
        other = deepcopy(config)
        other.training.seed += 1
        self.assertNotEqual(expected, choose_windows(mask, other, 19, samples=2, rank=0))

    def test_no_contiguous_window_and_invalid_sample_counts_fail(self):
        config = enabled_config()
        mask = torch.ones(3, 100, dtype=torch.bool)
        mask[:, 40:60] = False
        with self.assertRaisesRegex(ValueError, '0.5s连续有效'):
            choose_windows(mask, config, 0, samples=2)
        for value in (0, -1, True, 1., '2', None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, '正整数'):
                choose_windows(torch.ones(1, 48, dtype=torch.bool), config, 0, samples=value)
        batch = example(config, frames=43, batch_size=2)
        with self.assertRaisesRegex(ValueError, '0.5s连续有效'):
            coupled_waveform_objectives(None, {'mel': batch['mel']}, batch, config, None, 0)
        batch = example(config)
        for name in ('waveform_samples', 'flow_endpoint_samples'):
            for value in (0, -1, True, 1., '2', None):
                broken = deepcopy(config)
                setattr(broken.training, name, value)
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name + '.*正整数'):
                    coupled_waveform_objectives(None, {'mel': batch['mel']}, batch, broken, None, 0)

    def test_unequal_sample_means_full_phrase_and_fp32_render(self):
        """核验一次批化、原长独立噪声、B1 裁剪和不等 K 均值，真实 VJP 另验。"""
        config = enabled_config()
        batch = example(config, frames=118, batch_size=3)
        batch['frame_mask'][0, 100:] = False
        batch['frame_mask'][1, 72:] = False
        output = {'mel': batch['mel'], 'coarse_normalized_mel': batch['mel'].clone().requires_grad_(),
            'flow_hidden': batch['mel'].clone() * 2., 'code': -batch['mel'].clone(),
            'f0': batch['f0'], 'voiced': batch['voiced'],
            'source_filter': torch.randn(3, 118, 8, requires_grad=True)}
        calls, renders = [], []

        def endpoint(coarse, hidden, code, mask, noise, *, steps):
            calls.append((tuple(value.detach().clone() for value in (coarse, hidden, code, mask, noise)),
                {'steps': steps}))
            return coarse + noise * .01

        model = SimpleNamespace(flow=SimpleNamespace(endpoint=endpoint), wave_source=object())
        vocoder = SimpleNamespace(generator=SimpleNamespace(upp=512,
            source_phase=lambda f0: f0.double().repeat_interleave(512, 1)[:, None, :].cumsum(-1)))

        def render(vocoder, source, parameters, mel, f0, voiced, mask, noise, **kwargs):
            self.assertEqual(kwargs['phase'].dtype, torch.float64)
            self.assertEqual(kwargs['phase'].shape, (1, 1, mel.shape[1] * 512))
            renders.append({'dtypes': (mel.dtype, f0.dtype, parameters.dtype, noise.dtype),
                'autocast': torch.is_autocast_enabled('cpu'), 'noise': noise.detach().clone(),
                'phase': kwargs['phase'].detach().clone()})
            # 噪声实际进入输出，避免只检查记录却漏掉声源随机流对损失的影响。
            return (mel.mean(-1) + parameters[..., 0]).repeat_interleave(512, 1) + noise[:, 0] * .002

        def losses(predicted, target, *args, **kwargs):
            error = predicted - target
            return {'wave_stft': error.abs().mean(), 'wave_valley': error.square().mean(),
                'wave_macro': predicted.abs().mean(), 'wave_macro_delta': error.square().mean() * .5,
                'wave_hf_mod': error.abs().mean() * .25}

        with patch('training.waveform_training.render_acoustic_waveform', side_effect=render), \
                patch('training.waveform_training.waveform_objectives', side_effect=losses):
            for wave, flow in ((1, 1), (2, 1), (1, 2), (3, 2), (2, 3), (48, 48)):
                with self.subTest(wave=wave, flow=flow):
                    config.training.waveform_samples, config.training.flow_endpoint_samples = wave, flow
                    plan = choose_windows(audio_visible_mask(batch), config, 7, samples=max(wave, flow),
                        rank=1, sample_sequence=4, phrase_mask=batch['frame_mask'])
                    calls.clear()
                    renders.clear()
                    rng = torch.get_rng_state().clone()
                    with torch.autocast('cpu', dtype=torch.bfloat16):
                        actual = coupled_waveform_objectives(model, output, batch, config, vocoder, 7,
                            rank=1, sample_sequence=4)
                    self.assertEqual(len(calls), 1)
                    original_call = calls[0]
                    lengths, expected_source_noises = self._assert_endpoint_batch(original_call, output,
                        batch, config, plan, step=7, upsampling=512, rank=1, sample_sequence=4)
                    self.assertEqual(len(renders), min(wave, len(plan)))
                    original_renders = list(renders)
                    for position, record in enumerate(original_renders):
                        self.assertEqual(record['dtypes'], (torch.float32,) * 4)
                        self.assertFalse(record['autocast'])
                        torch.testing.assert_close(record['noise'], expected_source_noises[position], rtol=0, atol=0)
                    rows = []
                    for position, window in enumerate(plan):
                        # 同一原始句独立退化成 B1，必须裁到自己的自然右边界，
                        # Flow/声源噪声和整句相位不能因原批最长句或 K 改变而移动。
                        call_count, render_count = len(calls), len(renders)
                        with patch('training.waveform_training.choose_windows', return_value=[window]):
                            row = coupled_waveform_objectives(model, output, batch, config, vocoder, 7,
                                rank=1, sample_sequence=4)
                        rows.append(row)
                        self.assertEqual(len(calls), call_count + 1)
                        self.assertEqual(len(renders), render_count + 1)
                        _, row_source_noises = self._assert_endpoint_batch(calls[-1], output, batch,
                            config, [window], step=7, upsampling=512, rank=1, sample_sequence=4)
                        for observed, padded in zip(calls[-1][0], original_call[0]):
                            torch.testing.assert_close(observed, padded[position:position + 1, :lengths[position]],
                                rtol=0, atol=0)
                        torch.testing.assert_close(renders[-1]['noise'], expected_source_noises[position], rtol=0, atol=0)
                        torch.testing.assert_close(renders[-1]['noise'], row_source_noises[0], rtol=0, atol=0)
                        if position < len(original_renders):
                            torch.testing.assert_close(renders[-1]['phase'], original_renders[position]['phase'], rtol=0, atol=0)
                    for key in actual:
                        if key == 'total':
                            continue
                        count = min(flow if key == 'flow_endpoint' else wave, len(rows))
                        expected = torch.stack([row[key] for row in rows[:count]]).mean()
                        torch.testing.assert_close(actual[key], expected)
                    torch.testing.assert_close(actual['total'], sum(value for key, value in actual.items() if key != 'total'))
                    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)

    def test_internal_holes_reserve_halo_and_natural_edges_remain_usable(self):
        """内部边界必须有 32 帧上下文；自然边缘与短句不能被同样侵蚀。"""
        config = enabled_config()
        phrase = torch.ones(1, 260, dtype=torch.bool)
        visible = phrase.clone()
        visible[:, 100:110] = False
        for sequence in range(12):
            _, start, end = choose_window(visible, config, 3, phrase_mask=phrase, sample_sequence=sequence)
            first, last = window_context(visible[0], start, end)
            self.assertTrue(visible[:, first:last].all())
            if end <= 100:
                self.assertLessEqual(end, 68)
            else:
                self.assertGreaterEqual(start, 142)
        for length in (44, 48):
            mask = torch.ones(1, length, dtype=torch.bool)
            self.assertEqual(len(choose_windows(mask, config, 0, samples=2)), 1)
        # 一段完全位于内部的 107 帧 run，扣掉两侧 halo 后不足最短 44 帧。
        phrase = torch.ones(1, 140, dtype=torch.bool)
        visible = torch.zeros_like(phrase)
        visible[:, 16:123] = True
        with self.assertRaisesRegex(ValueError, 'context halo'):
            choose_window(visible, config, 0, phrase_mask=phrase)
        visible[:, 123] = True
        self.assertEqual(choose_window(visible, config, 0, phrase_mask=phrase), (0, 48, 92))
        # 各句末尾 collate padding 不属于内部缺失，不要求额外右 halo。
        phrase = torch.zeros(1, 100, dtype=torch.bool)
        phrase[:, :44] = True
        self.assertEqual(choose_window(phrase, config, 0, phrase_mask=phrase), (0, 0, 44))

    def test_microbatch_sequence_changes_plan_and_noise_deterministically(self):
        config = enabled_config()
        mask = torch.ones(12, 160, dtype=torch.bool)
        first = choose_windows(mask, config, 7, samples=2, sample_sequence=0)
        second = choose_windows(mask, config, 7, samples=2, sample_sequence=1)
        self.assertNotEqual(first, second)
        self.assertEqual(second, choose_windows(mask, config, 7, samples=2, sample_sequence=1))
        self.assertEqual(first[:1], choose_windows(mask, config, 7, samples=1, sample_sequence=0))
        noises = [torch.randn((1, 120, 128), generator=torch.Generator().manual_seed(
            sampling_seed(config, 7, rank=1, sample_sequence=sequence, phrase_index=2)))
            for sequence in (0, 1, 1)]
        self.assertFalse(torch.equal(noises[0], noises[1]))
        self.assertTrue(torch.equal(noises[1], noises[2]))

    def test_real_pcnsf_supervised_wave_ignores_invalid_hole_content_and_uses_full_phase(self):
        """固定模型条件，只改变无效孔洞的 GT，真实监督波形与各项损失逐值不变。"""
        from modules.neural.acoustic_waveform import render_acoustic_waveform

        config = enabled_config()
        config.model.hidden_size, config.model.num_heads = 16, 2
        config.model.encoder_layers = config.model.state_layers = 1
        config.model.phonator_layers = config.model.flow_layers = 1
        config.model.dropout = config.model.drop_path_rate = 0.
        model = AcousticSinger(config, 8, 1, 1).cpu().eval()
        vocoder = FrozenVocoder(Path(config.vocoder_checkpoint)).cpu()
        batch = example(config, frames=240)
        batch['audio_frame_mask'] = batch['frame_mask'].clone()
        batch['audio_frame_mask'][:, 96:104] = False
        visible = audio_visible_mask(batch)
        waves, phases = [], []
        with torch.no_grad():
            output = model(batch)
        # G：完整 frame_mask 下，孔洞位置的模型条件仍可通过全句 ODE 影响有效帧。
        # 零泄漏断言只针对未监督 GT；两路复用同一 output，不篡改模型生成的条件。
        changed_batch = {name: value.clone() for name, value in batch.items()}
        changed_batch['mel'][:, 96:104] = 27.
        changed_batch['waveform'][:, 96 * 512:104 * 512] = 9.
        changed_batch['state_target'][:, 96:104] = -.8
        plan = choose_windows(visible, config, 9, samples=2, sample_sequence=4,
            phrase_mask=batch['frame_mask'])
        self.assertEqual(len(plan), 1)
        _, start, end = plan[0]
        first, last = window_context(visible[0], start, end)
        expected_phase = vocoder.generator.source_phase(output['f0'].float())[:, :,
            first * vocoder.generator.upp:last * vocoder.generator.upp]

        def render(*args, **kwargs):
            self.assertTrue(args[6].all())
            self.assertEqual(kwargs['phase'].dtype, torch.float64)
            torch.testing.assert_close(kwargs['phase'], expected_phase, atol=0, rtol=0)
            audio = render_acoustic_waveform(*args, **kwargs)
            waves.append(audio[:, (start - first) * 512:(end - first) * 512].clone())
            phases.append(kwargs['phase'].clone())
            return audio

        with torch.no_grad(), patch('training.waveform_training.render_acoustic_waveform', side_effect=render):
            original = coupled_waveform_objectives(model, output, batch, config, vocoder, 9, sample_sequence=4)
            changed = coupled_waveform_objectives(model, output, changed_batch, config, vocoder, 9, sample_sequence=4)
        self.assertEqual(len(waves), 2)
        torch.testing.assert_close(waves[0], waves[1], atol=0, rtol=0)
        torch.testing.assert_close(phases[0], phases[1], atol=0, rtol=0)
        for name in original:
            torch.testing.assert_close(original[name], changed[name], atol=0, rtol=0)

    def test_eight_step_endpoint_updates_mel_flow_and_micro(self):
        """真实八步 Heun 和真实冻结 PC-NSF，覆盖多句、单句退化及两种不等 K。"""
        for batch_size, wave, flow in ((2, 2, 2), (1, 2, 2), (2, 2, 1), (2, 1, 2)):
            with self.subTest(batch_size=batch_size, waveform_samples=wave, flow_endpoint_samples=flow):
                config = enabled_config()
                config.model.hidden_size, config.model.num_heads = 16, 2
                config.model.encoder_layers = config.model.state_layers = 1
                config.model.phonator_layers = config.model.flow_layers = 1
                config.model.dropout = config.model.drop_path_rate = 0.
                config.model.gradient_checkpointing = True
                config.training.waveform_samples, config.training.flow_endpoint_samples = wave, flow
                model = AcousticSinger(config, 8, 1, 1).cpu().train()
                vocoder = FrozenVocoder(Path(config.vocoder_checkpoint)).cpu()
                batch = example(config, batch_size=batch_size)
                batch['f0'].requires_grad_(True)
                output = model(batch)
                plan = choose_windows(audio_visible_mask(batch), config, 0, samples=max(wave, flow),
                    phrase_mask=batch['frame_mask'])
                self.assertEqual(len(plan), min(max(wave, flow), batch_size))
                with patch.object(model.flow, 'endpoint', wraps=model.flow.endpoint) as endpoint, \
                        patch('training.waveform_training.render_acoustic_waveform', wraps=render_acoustic_waveform) as render:
                    values = coupled_waveform_objectives(model, output, batch, config, vocoder, 0)
                endpoint.assert_called_once()
                _, expected_source_noises = self._assert_endpoint_batch(
                    (endpoint.call_args.args, endpoint.call_args.kwargs), output, batch, config, plan,
                    step=0, upsampling=vocoder.generator.upp)
                self.assertEqual(render.call_count, min(wave, len(plan)))
                for call, expected_noise in zip(render.call_args_list, expected_source_noises):
                    self.assertEqual(call.args[3].shape[0], 1)
                    torch.testing.assert_close(call.args[7], expected_noise, rtol=0, atol=0)
                self.assertTrue(all(call.kwargs['phase'].requires_grad for call in render.call_args_list))
                values['total'].backward()
                self.assertIsNotNone(batch['f0'].grad)
                self.assertTrue(torch.isfinite(batch['f0'].grad).all())
                self.assertGreater(batch['f0'].grad.abs().sum().item(), 0.)
                self.assertTrue(all(torch.isfinite(value) for value in values.values()))
                for name in ('mel.weight', 'flow.output.weight', 'source_filter.weight'):
                    grad = dict(model.named_parameters())[name].grad
                    self.assertIsNotNone(grad, name)
                    self.assertTrue(torch.isfinite(grad).all(), name)
                    self.assertGreater(grad.abs().sum().item(), 0, name)
                self.assertFalse(any(parameter.grad is not None or parameter.requires_grad
                    for parameter in vocoder.parameters()))


def formal_cuda_gate():
    """主代理协调执行：384d 正式结构、B=2/K=2、真实中心窗及 BF16 前后向。"""
    import json
    import time

    from training.runner import source_identity
    from utils.checkpoint import atomic_json, file_sha256

    config = load_config('configs/acoustic.yaml')
    expected = (384, 6, 6, 3, 12, 6, 4, 15)
    actual = tuple(getattr(config.model, name) for name in ('hidden_size', 'num_heads',
        'encoder_layers', 'state_layers', 'phonator_layers', 'flow_layers', 'ffn_multiplier', 'kernel_size'))
    if actual != expected or config.model.flow_steps != 8:
        raise RuntimeError('正式 coupled CUDA 门禁只接受 384d/6头/6-3-12-6/FFN4/八步配置')
    if (config.training.waveform_samples, config.training.flow_endpoint_samples) != (2, 2):
        raise RuntimeError('正式 coupled CUDA 门禁要求正式配置 waveform_samples=flow_endpoint_samples=2')
    config.loss.waveform_start_step = config.loss.flow_endpoint_start_step = 0
    config.loss.waveform_warmup_steps = config.loss.flow_endpoint_warmup_steps = 1
    if not torch.cuda.is_available():
        raise RuntimeError('正式 coupled 门禁要求真实 CUDA')
    torch.manual_seed(config.training.seed)
    identity = source_identity()
    # source_files 绑定数学实现、当前正式配置及本门禁，不依赖其它 worker 的全树改动。
    names = sorted({path.as_posix() for folder in ('basics', 'modules')
        for path in Path(folder).rglob('*.py')} | {
        'training/runner.py', 'training/waveform_training.py', 'training/waveform_losses.py',
        'training/physical_objective.py', 'training/context.py', 'test/test_v3_coupled_endpoint.py',
        'configs/base.yaml', 'configs/acoustic.yaml'})
    source_files = {name: file_sha256(Path(name)) for name in names}
    vocoder_sha256 = file_sha256(Path(config.vocoder_checkpoint))
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = AcousticSinger(config, 500, 20, 3).cuda().train()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != 129226648:
        raise RuntimeError(f'正式 384d ACO 参数量不符：{parameters}')
    vocoder = FrozenVocoder(Path(config.vocoder_checkpoint)).cuda()
    batch = example(config, 'cuda', frames=48, batch_size=2)
    plan = choose_windows(batch['frame_mask'], config, 0, samples=2)
    if len(plan) != 2 or len({index for index, _, _ in plan}) != 2:
        raise RuntimeError('正式 CUDA 门禁没有选中两条不同有效乐句')
    # 包装真实调用以记录实际时轴、步数和精度；不替换数学实现或截断 VJP。
    from modules.neural.acoustic_waveform import render_acoustic_waveform
    render_evidence = []

    def audited_render(vocoder, source, parameters, mel, f0, voiced, mask, noise, **kwargs):
        dtypes = (parameters.dtype, mel.dtype, f0.dtype, noise.dtype)
        if dtypes != (torch.float32,) * 4 or torch.is_autocast_enabled('cuda'):
            raise RuntimeError('正式 coupled 声码器没有严格在 FP32 且关闭 autocast 下执行')
        index, start, end = plan[len(render_evidence)]
        first, last = window_context(batch['frame_mask'][index], start, end)
        expected_phase = vocoder.generator.source_phase(output['f0'][index:index + 1].float())
        expected_phase = expected_phase[:, :, first * vocoder.generator.upp:last * vocoder.generator.upp]
        phase = kwargs.get('phase')
        if phase is None or phase.dtype != torch.float64 or not torch.equal(phase, expected_phase):
            raise RuntimeError('正式 coupled 声码器没有复用整句相位的精确切片')
        render_evidence.append({'frames': mel.shape[1], 'dtype': 'float32', 'autocast': False,
            'full_phrase_phase_slice': True, 'phase_dtype': 'float64'})
        return render_acoustic_waveform(vocoder, source, parameters, mel, f0, voiced, mask, noise, **kwargs)

    with patch.object(model.flow, 'endpoint', wraps=model.flow.endpoint) as endpoint, \
            patch('training.waveform_training.render_acoustic_waveform', side_effect=audited_render):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            output = model(batch)
            values = coupled_waveform_objectives(model, output, batch, config, vocoder, 0)
    endpoint_evidence = [{'batch_size': call.args[0].shape[0],
        'frames': call.args[0].shape[1], 'steps': call.kwargs['steps']}
        for call in endpoint.call_args_list]
    if endpoint_evidence != [{'batch_size': 2, 'frames': 48, 'steps': 8}] or len(render_evidence) != 2:
        raise RuntimeError('正式 CUDA 门禁必须单次批化两条完整句八步终点，并执行两次 FP32 声码器')
    if not all(torch.isfinite(value) for value in values.values()):
        raise RuntimeError('正式 384d CUDA coupled loss 非有限')
    values['total'].backward()
    torch.cuda.synchronize()
    gradients = {}
    for name in ('mel.weight', 'flow.output.weight', 'source_filter.weight'):
        grad = dict(model.named_parameters())[name].grad
        if grad is None or not torch.isfinite(grad).all() or grad.abs().sum() <= 0:
            raise RuntimeError(f'正式384d梯度门禁失败：{name}')
        gradients[name] = float(grad.float().norm())
    if any(parameter.grad is not None or parameter.requires_grad for parameter in vocoder.parameters()):
        raise RuntimeError('冻结声码器权重出现梯度')
    if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()):
        raise RuntimeError('正式 384d coupled 模型存在非有限梯度')
    if (identity != source_identity()
            or any(file_sha256(Path(name)) != digest for name, digest in source_files.items())
            or file_sha256(Path(config.vocoder_checkpoint)) != vocoder_sha256):
        raise RuntimeError('CUDA 门禁期间源码或声码器发生变化，请在主代理汇总稳定源码后重跑')
    result = {'passed': True, 'schema_version': 3, 'source_identity': identity, 'source_files': source_files,
        'device': torch.cuda.get_device_name(0), 'parameters': parameters,
        'hidden_size': 384, 'flow_steps': 8, 'model_config': config.to_dict()['model'],
        'batch_size': 2, 'waveform_samples': 2, 'flow_endpoint_samples': 2,
        'actual_waveform_samples': len(render_evidence),
        'actual_flow_endpoint_samples': sum(call['batch_size'] for call in endpoint_evidence),
        'actual_flow_endpoint_calls': len(endpoint_evidence),
        'without_replacement': True, 'all_gradients_finite': True, 'full_phrase_phase_slice': True,
        'all_required_gradients_finite_and_nonzero': True,
        'endpoint_calls': endpoint_evidence, 'vocoder_calls': render_evidence,
        'phrase_indices': [index for index, _, _ in plan], 'windows': [list(window) for window in plan],
        'frames': 48, 'waveform_gradient_mode': 'coupled', 'autocast': 'bf16',
        'vocoder_dtype': 'float32', 'vocoder_sha256': vocoder_sha256,
        'frozen_vocoder': True, 'gradient_norms': gradients, 'optimizer_updates': 0,
        'losses': {key: float(value.detach()) for key, value in values.items()},
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'seconds': time.perf_counter() - started}
    path = Path('artifacts/v3_gates/coupled_384_cuda.json')
    atomic_json(path, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


if __name__ == '__main__':
    import sys
    if '--formal-cuda' in sys.argv:
        formal_cuda_gate()
    else:
        unittest.main()
