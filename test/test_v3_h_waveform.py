"""H.1 波形目标的实际信号、边界隔离与有限 VJP 门禁；不启动训练。"""
from __future__ import annotations

import math
import unittest
from unittest.mock import patch

import torch

from training.waveform_losses import (
    glottal_tilt_loss, harmonic_spectral_statistics, hf_glottal_modulation,
    interharmonic_valley_loss, lf_cycle_coherence, lf_cycle_coherence_loss,
    waveform_objectives,
)


class HWaveformTests(unittest.TestCase):
    """合成信号有可知真值，随机种子固定；不读取语料、模型或缓存。"""

    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.old_threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        self.sr, self.hop, self.frames = 44100, 512, 32
        self.mask = torch.ones((1, self.frames), dtype=torch.bool)
        self.f0 = torch.full((1, self.frames), 220., dtype=torch.float64)
        self.time = torch.arange(self.frames * self.hop, dtype=torch.float64)[None] / self.sr
        self.generator = torch.Generator().manual_seed(61723)

    def tone(self, frequency, amplitude=.2, phase=0.):
        return amplitude * torch.sin(2 * math.pi * frequency * self.time + phase)

    def noise(self):
        return torch.randn(self.time.shape, dtype=self.time.dtype, generator=self.generator)

    def losses(self, p, y, f0=None, voiced=None, mask=None):
        return waveform_objectives(p, y, self.f0 if f0 is None else f0,
            self.mask if voiced is None else voiced, self.mask if mask is None else mask,
            sample_rate=self.sr, hop=self.hop)

    def harmonic_target(self, valley_ratio=.03, low_gain=1., high_gain=1.):
        # 2048 和 4096 两种窗均严格对齐格点，以独立解析真值核验双频带权重。
        fundamental = self.sr / 2048 * 12
        signal = torch.zeros_like(self.time)
        for index in range(1, int(10000 / fundamental) + 1):
            signal += self.tone(index * fundamental, .025)
            valley = (index + .5) * fundamental
            if 2000 <= valley <= 10000:
                gain = low_gain if valley < 4500 else high_gain
                signal += self.tone(valley, .025 * valley_ratio * gain)
        return signal, torch.full_like(self.f0, fundamental)

    def test_public_keys_and_unscaled_new_losses(self):
        target = self.tone(220) + .01 * self.noise()
        predicted = (target + .06 * self.noise()).requires_grad_()
        terms = self.losses(predicted, target)
        self.assertEqual(set(terms), {'wave_stft', 'wave_valley', 'wave_hf_mod',
            'wave_macro', 'wave_macro_delta', 'lf_cycle_coherence', 'glottal_tilt'})
        torch.testing.assert_close(terms['lf_cycle_coherence'],
            lf_cycle_coherence_loss(predicted, target, self.f0, self.mask, self.mask))
        torch.testing.assert_close(terms['glottal_tilt'],
            glottal_tilt_loss(predicted, target, self.f0, self.mask, self.mask))
        self.assertTrue(all(value.ndim == 0 and torch.isfinite(value) for value in terms.values()))
        sum(terms.values()).backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertGreater(predicted.grad.abs().sum().item(), 0)

    def test_periodic_skeleton_high_coherence_and_subsample_lag(self):
        # 此 F0 的周期是 27.55 样点，硬取整会产生约 0.5% 相关度误差。
        frequency = 1600.5
        f0 = torch.full_like(self.f0, frequency)
        coherence, valid = lf_cycle_coherence(self.tone(frequency), f0, self.mask, self.mask)
        self.assertEqual(coherence.shape, self.mask.shape)
        self.assertEqual(valid.dtype, torch.bool)
        self.assertGreater(valid.sum().item(), 0)
        self.assertGreater(coherence[valid].min().item(), .9995)
        lag = self.sr / frequency
        integer_reference = math.cos(2 * math.pi * (round(lag) - lag) / lag)
        self.assertGreater(coherence[valid].mean().item(), integer_reference + .003)

    def test_lf_single_sided_relative_target_and_finite_nonzero_vjp(self):
        clean = self.tone(220)
        noisy = (clean + .7 * self.noise()).requires_grad_()
        loss = lf_cycle_coherence_loss(noisy, clean, self.f0, self.mask, self.mask)
        self.assertGreater(loss.item(), 1e-4)
        loss.backward()
        self.assertTrue(torch.isfinite(noisy.grad).all())
        self.assertGreater(noisy.grad.abs().sum().item(), 0)
        reverse = lf_cycle_coherence_loss(clean, noisy.detach(), self.f0, self.mask, self.mask)
        self.assertEqual(reverse.item(), 0.)

    def test_lf_does_not_impose_phase_or_constant_absolute_target(self):
        target = self.tone(220)
        shifted = self.tone(220, phase=1.17)
        self.assertLess(lf_cycle_coherence_loss(shifted, target, self.f0, self.mask, self.mask).item(), 1e-6)
        noisy = target + .6 * self.noise()
        self.assertEqual(lf_cycle_coherence_loss(noisy, noisy, self.f0, self.mask, self.mask).item(), 0.)

    def test_lf_lowpass_rejects_high_band_but_preserves_low_band_error(self):
        target = self.tone(220)
        high = lf_cycle_coherence_loss(target + self.tone(6900), target, self.f0, self.mask, self.mask)
        low = lf_cycle_coherence_loss(target + self.tone(430), target, self.f0, self.mask, self.mask)
        self.assertLess(high.item(), 1e-6)
        self.assertGreater(low.item(), 1e-4)

    def test_known_h1_h2_a3_and_singer_formant_db_at_both_resolutions(self):
        f0 = self.sr / 2048 * 10
        signal = self.tone(f0, .4) + self.tone(2 * f0, .2) + self.tone(14 * f0, .05)
        for size in (2048, 4096):
            with self.subTest(size=size):
                stats = harmonic_spectral_statistics(signal, torch.full_like(self.f0, f0),
                    self.mask, self.mask, size=size)
                valid = stats['valid']
                self.assertGreater(valid.sum().item(), 0)
                for key, expected in (('h1_h2_db', 20 * math.log10(2)),
                        ('h1_a3_db', 20 * math.log10(8)),
                        ('sf_db', 10 * math.log10(.05**2 / (.4**2 + .2**2 + .05**2)))):
                    torch.testing.assert_close(stats[key][valid],
                        torch.full_like(stats[key][valid], expected), rtol=0, atol=1e-7)
                self.assertEqual(stats['pvr_2_4p5k_db'].shape, self.mask.shape)
                self.assertEqual(stats['pvr_4p5_10k_db'].shape, self.mask.shape)

    def test_glottal_tilt_responds_to_h2_and_a3_and_keeps_gain_invariance(self):
        f0 = self.sr / 2048 * 10
        label = torch.full_like(self.f0, f0)
        h1, h2, a3 = self.tone(f0, .4), self.tone(2 * f0, .2), self.tone(14 * f0, .05)
        target = h1 + h2 + a3
        self.assertLess(glottal_tilt_loss(.6 * target, target, label, self.mask, self.mask).item(), 1e-12)
        for predicted in (h1 + 2 * h2 + a3, h1 + h2 + 3 * a3):
            with self.subTest(change=float(predicted.abs().mean())):
                predicted.requires_grad_()
                loss = glottal_tilt_loss(predicted, target, label, self.mask, self.mask)
                self.assertGreater(loss.item(), 1)
                loss.backward()
                self.assertTrue(torch.isfinite(predicted.grad).all())
                self.assertGreater(predicted.grad.abs().sum().item(), 0)

    def test_valley_analytic_soft_weight_is_not_normalized_away(self):
        for ratio, weight in ((.03, 1.), (.4, .25), (.1, 8 / 14)):
            with self.subTest(gt_valley_ratio=ratio):
                target, f0 = self.harmonic_target(ratio)
                predicted, _ = self.harmonic_target(ratio, 2., 2.)
                loss = interharmonic_valley_loss(predicted, target, f0, self.mask, self.mask)
                self.assertAlmostEqual(loss.item(), weight * math.log(2), places=8)

    def test_valley_two_bands_have_equal_weight_despite_different_harmonic_counts(self):
        target, f0 = self.harmonic_target()
        losses = []
        for low, high in ((2., 1.), (1., 2.)):
            predicted, _ = self.harmonic_target(low_gain=low, high_gain=high)
            loss = interharmonic_valley_loss(predicted, target, f0, self.mask, self.mask)
            losses.append(loss)
            self.assertAlmostEqual(loss.item(), math.log(2) / 2, places=8)
        torch.testing.assert_close(*losses, rtol=0, atol=1e-8)

    def test_valley_does_not_erase_gt_breathiness_or_penalize_cleaner_prediction(self):
        target, f0 = self.harmonic_target(.4)
        self.assertEqual(interharmonic_valley_loss(target, target, f0, self.mask, self.mask).item(), 0.)
        clean, _ = self.harmonic_target(.4, .5, .5)
        self.assertLess(interharmonic_valley_loss(clean, target, f0, self.mask, self.mask).item(), 1e-10)

    def test_gt_and_f0_are_labels_with_no_gradient(self):
        target = (self.tone(220) + .015 * self.noise()).requires_grad_()
        predicted = (target.detach() + .1 * self.noise()).requires_grad_()
        f0 = self.f0.clone().requires_grad_()
        terms = self.losses(predicted, target, f0=f0)
        (terms['lf_cycle_coherence'] + terms['glottal_tilt'] + terms['wave_valley']).backward()
        self.assertIsNone(target.grad)
        self.assertIsNone(f0.grad)
        self.assertTrue(torch.isfinite(predicted.grad).all())

    def test_pure_silence_all_losses_and_vjp_are_exact_zero(self):
        predicted = torch.zeros_like(self.time, requires_grad=True)
        target = torch.zeros_like(predicted)
        terms = self.losses(predicted, target)
        for key, value in terms.items():
            self.assertTrue(torch.isfinite(value), key)
            self.assertEqual(value.item(), 0., key)
        sum(terms.values()).backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertEqual(predicted.grad.count_nonzero().item(), 0)
        coherence, valid = lf_cycle_coherence(target, self.f0, self.mask, self.mask)
        self.assertFalse(valid.any())
        self.assertEqual(coherence.count_nonzero().item(), 0)

    def test_all_padding_nonfinite_payload_cannot_poison_values_or_vjp(self):
        mask = torch.zeros_like(self.mask)
        predicted = torch.full_like(self.time, float('nan'), requires_grad=True)
        target = torch.full_like(self.time, float('inf'))
        f0 = torch.full_like(self.f0, float('nan'))
        terms = self.losses(predicted, target, f0=f0, mask=mask)
        self.assertTrue(all(torch.isfinite(value) and value.item() == 0 for value in terms.values()))
        sum(terms.values()).backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertEqual(predicted.grad.count_nonzero().item(), 0)

    def test_all_unvoiced_new_objectives_and_hf_have_exact_zero_gradient(self):
        voiced = torch.zeros_like(self.mask)
        predicted = self.noise().requires_grad_()
        target = self.noise()
        terms = self.losses(predicted, target, voiced=voiced)
        # 旧宽带谱与宏观包络仍监督清辅音；新增物理有声目标必须严格为零。
        selected = [terms[key] for key in ('lf_cycle_coherence', 'glottal_tilt', 'wave_valley', 'wave_hf_mod')]
        self.assertTrue(all(value.item() == 0 for value in selected))
        sum(selected).backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertEqual(predicted.grad.count_nonzero().item(), 0)

    def test_context_prefix_padding_and_internal_hole_zero_leakage_in_all_keys(self):
        mask = self.mask.clone()
        mask[:, :5] = False
        mask[:, 15:17] = False
        mask[:, -4:] = False
        samples = mask.repeat_interleave(self.hop, 1)
        target = self.tone(220) + .02 * self.noise()
        predicted = target + .06 * self.noise()
        reference = predicted.clone().requires_grad_()
        expected = self.losses(reference, target, mask=mask)
        sum(expected.values()).backward()
        changed = torch.where(samples, predicted, float('nan')).requires_grad_()
        changed_target = torch.where(samples, target, float('inf'))
        changed_f0 = torch.where(mask, self.f0, float('nan'))
        actual = self.losses(changed, changed_target, f0=changed_f0, mask=mask)
        sum(actual.values()).backward()
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0, msg=key)
        torch.testing.assert_close(changed.grad, reference.grad, rtol=0, atol=0)
        self.assertEqual(changed.grad[~samples].count_nonzero().item(), 0)
        self.assertGreater(changed.grad[samples].abs().sum().item(), 0)

    def test_voiced_support_cannot_read_unvoiced_fft_neighbours(self):
        voiced = self.mask.clone()
        voiced[:, :6] = False
        voiced[:, 15:17] = False
        voiced[:, -3:] = False
        active = voiced.repeat_interleave(self.hop, 1)
        target = self.tone(220) + .02 * self.noise()
        predicted = target + .06 * self.noise()
        for loss_function in (lf_cycle_coherence_loss, glottal_tilt_loss, interharmonic_valley_loss):
            with self.subTest(function=loss_function.__name__):
                original = predicted.clone().requires_grad_()
                changed = torch.where(active, predicted, float('nan')).requires_grad_()
                a = loss_function(original, target, self.f0, voiced, self.mask)
                b = loss_function(changed, torch.where(active, target, float('inf')), self.f0, voiced, self.mask)
                a.backward()
                b.backward()
                torch.testing.assert_close(a, b, rtol=0, atol=0)
                torch.testing.assert_close(original.grad, changed.grad, rtol=0, atol=0)
                self.assertEqual(changed.grad[~active].count_nonzero().item(), 0)

    def test_disconnected_runs_do_not_share_period_or_spectral_statistics(self):
        mask = self.mask.clone()
        mask[:, 15:18] = False
        original = self.tone(220) + .03 * self.noise()
        changed = original.clone()
        changed[:, 18 * self.hop:] += self.noise()[:, 18 * self.hop:]
        changed.requires_grad_()
        a, av = lf_cycle_coherence(original, self.f0, mask, mask)
        b, bv = lf_cycle_coherence(changed, self.f0, mask, mask)
        torch.testing.assert_close(a[:, :15], b[:, :15], rtol=0, atol=0)
        torch.testing.assert_close(av, bv, rtol=0, atol=0)
        a_stats = harmonic_spectral_statistics(original, self.f0, mask, mask)
        b_stats = harmonic_spectral_statistics(changed, self.f0, mask, mask)
        for key in a_stats:
            torch.testing.assert_close(a_stats[key][:, :15], b_stats[key][:, :15], rtol=0, atol=0)
        (b[:, :15].sum() + b_stats['h1_a3_db'][:, :15].sum()).backward()
        self.assertEqual(changed.grad[:, 15 * self.hop:].count_nonzero().item(), 0)

    def test_short_valid_islands_do_not_borrow_filter_or_stft_support(self):
        mask = torch.zeros_like(self.mask)
        mask[:, ::3] = True
        predicted = self.noise().requires_grad_()
        target = self.noise()
        for function in (lf_cycle_coherence_loss, glottal_tilt_loss, interharmonic_valley_loss):
            value = function(predicted, target, self.f0, self.mask, mask)
            self.assertEqual(value.item(), 0.)
            gradient, = torch.autograd.grad(value, predicted, retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertEqual(gradient.count_nonzero().item(), 0)

    def test_nonfinite_and_out_of_range_f0_is_not_clamped_into_supervision(self):
        for label in (0., -220., 20., float('nan'), float('inf')):
            with self.subTest(f0=label):
                f0 = torch.full_like(self.f0, label)
                predicted = self.noise().requires_grad_()
                target = self.noise()
                loss = sum(function(predicted, target, f0, self.mask, self.mask)
                    for function in (lf_cycle_coherence_loss, glottal_tilt_loss, interharmonic_valley_loss))
                self.assertEqual(loss.item(), 0.)
                loss.backward()
                self.assertTrue(torch.isfinite(predicted.grad).all())
                self.assertEqual(predicted.grad.count_nonzero().item(), 0)

    def test_statistics_inference_then_training_do_not_cache_inference_tensors(self):
        signal = self.tone(220) + .03 * self.noise()
        with torch.inference_mode():
            lf_cycle_coherence(signal, self.f0, self.mask, self.mask)
            harmonic_spectral_statistics(signal, self.f0, self.mask, self.mask)
        predicted = signal.clone().requires_grad_()
        stats = harmonic_spectral_statistics(predicted, self.f0, self.mask, self.mask)
        coherence, _ = lf_cycle_coherence(predicted, self.f0, self.mask, self.mask)
        (coherence.sum() + stats['h1_h2_db'].sum()).backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())

    def test_directional_vjp_matches_finite_difference_for_each_new_loss(self):
        target = self.tone(220) + .01 * self.noise()
        predicted = (target + .08 * self.noise()).requires_grad_()
        direction = self.noise()
        direction /= direction.norm()
        for function in (lf_cycle_coherence_loss, glottal_tilt_loss, interharmonic_valley_loss):
            with self.subTest(function=function.__name__):
                loss = function(predicted, target, self.f0, self.mask, self.mask)
                gradient, = torch.autograd.grad(loss, predicted)
                analytic = (gradient * direction).sum()
                step = 1e-5
                plus = function(predicted.detach() + step * direction, target, self.f0, self.mask, self.mask)
                minus = function(predicted.detach() - step * direction, target, self.f0, self.mask, self.mask)
                numeric = (plus - minus) / (2 * step)
                torch.testing.assert_close(analytic, numeric, rtol=2e-4, atol=1e-8)

    def test_float32_and_cuda_vjp_for_silence_tiny_and_regular_audio(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            for scale in (0., 1e-9, .03):
                with self.subTest(device=device, scale=scale):
                    predicted = (self.noise() * scale).float().to(device).requires_grad_()
                    target = (self.tone(220) * scale).float().to(device)
                    terms = self.losses(predicted, target, f0=self.f0.float().to(device),
                        voiced=self.mask.to(device), mask=self.mask.to(device))
                    self.assertTrue(all(torch.isfinite(value) for value in terms.values()))
                    sum(terms.values()).backward()
                    self.assertTrue(torch.isfinite(predicted.grad).all())

    def test_hf_retains_batch_api_and_invalid_regions_have_zero_vjp(self):
        mask = self.mask.clone()
        mask[:, :6] = False
        sample_mask = mask.repeat_interleave(self.hop, 1)
        signal = (1 + .5 * torch.sin(2 * math.pi * 220 * self.time)) * self.tone(7000)
        predicted = torch.where(sample_mask, signal, float('nan')).requires_grad_()
        corr, valid = hf_glottal_modulation(predicted, self.f0, self.mask, mask)
        self.assertEqual(corr.shape, (1,))
        self.assertTrue(valid.all())
        self.assertGreater(corr.min().item(), .99)
        corr.sum().backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertEqual(predicted.grad[~sample_mask].count_nonzero().item(), 0)

    def test_invalid_shape_and_mask_dtype_are_rejected(self):
        signal = self.tone(220)
        for function in (lf_cycle_coherence, harmonic_spectral_statistics):
            with self.subTest(function=function.__name__):
                with self.assertRaises(ValueError):
                    function(signal[:, :-1], self.f0, self.mask, self.mask)
                with self.assertRaises(ValueError):
                    function(signal, self.f0, self.mask, self.mask.float())
                with self.assertRaises(ValueError):
                    function(signal, self.f0, self.mask, self.mask, size=31)

    def test_nonfinite_supported_prediction_and_gt_fail_in_direct_and_wrapped_losses(self):
        # 有效区模型故障与 padding/清音未知载荷不同：绝不能因预测 NaN 而关闭监督。
        functions = (lf_cycle_coherence_loss, glottal_tilt_loss,
                     interharmonic_valley_loss, waveform_objectives)
        for role, exception in (('prediction', FloatingPointError), ('target', ValueError)):
            for bad in (float('nan'), float('inf'), -float('inf')):
                predicted = self.tone(220) + .05 * self.noise()
                target = self.tone(220) + .01 * self.noise()
                corrupted = predicted if role == 'prediction' else target
                corrupted[:, 11 * self.hop] = bad
                predicted.requires_grad_()
                for function in functions:
                    with self.subTest(role=role, bad=bad, function=function.__name__):
                        with self.assertRaisesRegex(exception, 'NaN/Inf'):
                            function(predicted, target, self.f0, self.mask, self.mask)
                self.assertIsNone(predicted.grad)

    def test_sparse_and_all_nonfinite_prediction_cannot_turn_losses_into_zero(self):
        # 审查中真实反例：每 1024 点一个 NaN，即可让所有完整谐波窗退出。
        # 两侧原始输入均须在第一次清洗前校验；GT 同样不能被补成有限的零目标。
        for role, exception in (('prediction', FloatingPointError), ('target', ValueError)):
            for pattern in ('sparse', 'all'):
                predicted = self.tone(220) + .05 * self.noise()
                target = self.tone(220) + .01 * self.noise()
                corrupted = predicted if role == 'prediction' else target
                corrupted[:, ::1024 if pattern == 'sparse' else 1] = float('nan')
                predicted.requires_grad_()
                with self.subTest(role=role, pattern=pattern):
                    with patch('training.waveform_losses._clean_audio',
                               side_effect=AssertionError('必须先检查原始有效输入，再清洗')) as clean:
                        with self.assertRaisesRegex(exception, 'NaN/Inf'):
                            self.losses(predicted, target)
                        clean.assert_not_called()

    def test_public_statistics_reject_nonfinite_supported_audio(self):
        signal = self.tone(220)
        signal[:, 12 * self.hop] = float('inf')
        for function in (lf_cycle_coherence, harmonic_spectral_statistics, hf_glottal_modulation):
            with self.subTest(function=function.__name__), self.assertRaisesRegex(FloatingPointError, 'NaN/Inf'):
                function(signal, self.f0, self.mask, self.mask)

    def test_wrapper_unvoiced_nonfinite_payload_keeps_harmonic_values_and_vjp_isolated(self):
        # 旧宽带谱/宏观项仍监督清辅音；此处仅核验 H.1 有声项的清音边界。
        voiced = self.mask.clone()
        voiced[:, :5] = False
        voiced[:, 15:17] = False
        voiced[:, -3:] = False
        active = voiced.repeat_interleave(self.hop, 1)
        target = self.tone(220) + .01 * self.noise()
        prediction = target + .08 * self.noise()
        original = prediction.clone().requires_grad_()
        changed = torch.where(active, prediction, float('nan')).requires_grad_()
        a = self.losses(original, target, voiced=voiced)
        b = self.losses(changed, torch.where(active, target, float('inf')), voiced=voiced)
        keys = ('lf_cycle_coherence', 'glottal_tilt', 'wave_valley', 'wave_hf_mod')
        for key in keys:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        ga, = torch.autograd.grad(sum(a[key] for key in keys), original)
        gb, = torch.autograd.grad(sum(b[key] for key in keys), changed)
        torch.testing.assert_close(ga, gb, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(gb).all())
        self.assertEqual(gb[~active].count_nonzero().item(), 0)
        self.assertGreater(gb[active].abs().sum().item(), 0.)

    def test_cuda_nonfinite_supported_audio_fails_before_any_fft(self):
        if not torch.cuda.is_available():
            self.skipTest('当前真实环境无 CUDA')
        signal = self.tone(220).float().cuda()
        mask, f0 = self.mask.cuda(), self.f0.float().cuda()
        for role, exception in (('prediction', FloatingPointError), ('target', ValueError)):
            predicted, target = signal.clone(), signal.clone()
            (predicted if role == 'prediction' else target)[:, 4 * self.hop] = float('nan')
            predicted.requires_grad_()
            with self.subTest(role=role), self.assertRaisesRegex(exception, 'NaN/Inf'):
                waveform_objectives(predicted, target, f0, mask, mask)

    def test_batch_statistics_and_vjp_match_independent_rows_with_varying_f0(self):
        f0 = torch.cat((self.f0, torch.linspace(110, 330, self.frames)[None].double()))
        mask = self.mask.expand(2, -1).clone()
        mask[1, :5] = False
        phase = (f0.repeat_interleave(self.hop, 1) / self.sr).cumsum(-1) * (2 * math.pi)
        signal = (.2 * phase.sin() + .04 * phase.mul(2).sin()).requires_grad_()
        coherence, valid = lf_cycle_coherence(signal, f0, mask, mask)
        stats = harmonic_spectral_statistics(signal, f0, mask, mask)
        reference_loss = signal.sum() * 0
        for index in range(2):
            row, row_valid = lf_cycle_coherence(signal[index:index + 1], f0[index:index + 1],
                mask[index:index + 1], mask[index:index + 1])
            torch.testing.assert_close(coherence[index:index + 1], row, rtol=0, atol=0)
            torch.testing.assert_close(valid[index:index + 1], row_valid, rtol=0, atol=0)
            row_stats = harmonic_spectral_statistics(signal[index:index + 1], f0[index:index + 1],
                mask[index:index + 1], mask[index:index + 1])
            for key in stats:
                torch.testing.assert_close(stats[key][index:index + 1], row_stats[key], rtol=0, atol=0)
            reference_loss = reference_loss + row.sum() + row_stats['h1_a3_db'].sum()
        reference_grad, = torch.autograd.grad(reference_loss, signal, retain_graph=True)
        batch_grad, = torch.autograd.grad(coherence.sum() + stats['h1_a3_db'].sum(), signal)
        torch.testing.assert_close(reference_grad, batch_grad, rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
