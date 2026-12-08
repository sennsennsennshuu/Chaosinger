"""G.6 / flash 第7节：VR 双轨、高频 dBFS、独立门控和真实模型对照。

普通 CPU 单测只用显式替身；真实 59MB 权重门禁通过 CHAOSINGER_RUN_REAL_VR=1
单独启用并固定 CPU，不申请 GPU、不下载、不写模型或工程目录外临时文件。
"""
from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

from basics.contract import STATE_INDEX, contract_hash
from preprocessing import vr_separator as vr
from preprocessing.v3_features import extract_features, waveform_features
from test.test_v3_preprocessing import fixture, TestVRSeparator


class KnownTracksSeparator:
    """以已知分量测试 HF 数学和调用链；绝不代表神经网络的识别准确率。"""

    def __init__(self, harmonic):
        self.harmonic = np.asarray(harmonic, dtype=np.float32)
        self.calls = 0

    def separate(self, waveform, sample_rate):
        self.calls += 1
        return self.harmonic.copy(), np.asarray(waveform, np.float32) - self.harmonic


def _sine(frequency, *, seconds=.24, amplitude=1., sample_rate=44100):
    times = np.arange(round(sample_rate * seconds), dtype=np.float64) / sample_rate
    return (amplitude * np.sin(2 * np.pi * frequency * times)).astype(np.float32)


class TestV3VRBandPower(unittest.TestCase):
    def test_full_scale_sine_is_minus_three_dbfs_in_each_hf_band(self):
        for index, frequency in enumerate((7000., 10000., 14000., 18000.)):
            with self.subTest(frequency=frequency):
                wave = _sine(frequency)
                result = vr.hf_band_features(wave, np.zeros_like(wave), 44100)
                self.assertEqual(result['values'].shape, (len(wave) // 512, 8))
                np.testing.assert_allclose(result['values'][3:-3, index], -3.0103, atol=.001)
                np.testing.assert_array_equal(result['values'][3:-3, 4:], -120.)
                self.assertTrue(result['mask'].all())
                self.assertTrue((result['weights'] == 1).all())
                self.assertTrue((result['values'] >= -120).all())
                self.assertTrue((result['values'] <= 20).all())

    def test_harmonic_then_aperiodic_order_and_known_contrast(self):
        harmonic, aperiodic = _sine(7000, amplitude=.4), _sine(7000, amplitude=.04)
        out = vr.hf_band_features(harmonic, aperiodic, 44100)
        np.testing.assert_allclose(out['values'][3:-3, 0] - out['values'][3:-3, 4], 20., atol=.002)

    def test_silence_has_no_truth_and_explicit_power_floor_is_minus_120(self):
        wave = np.zeros(4096, np.float32)
        out = vr.hf_band_features(wave, wave, 44100)
        self.assertFalse(out['mask'].any())
        self.assertFalse(out['weights'].any())
        self.assertFalse(out['values'].any())
        measured = vr.hf_band_features(wave, wave, 44100, signal_mask=np.ones(8, bool))
        np.testing.assert_array_equal(measured['values'], -120.)

    def test_original_nyquist_and_explicit_bandlimit_gate_without_fake_hf(self):
        wave = _sine(7000, amplitude=.1)
        for source_rate, bandlimit, expected in ((16000, None, [True, False, False, False]),
                (44100, 11000., [True, False, False, False]),
                (12000, None, [False] * 4), (32000, None, [True, True, True, False])):
            with self.subTest(source_rate=source_rate, bandlimit=bandlimit):
                result = vr.hf_band_features(wave, wave * 0, 44100,
                    source_sample_rate=source_rate, source_bandlimit_hz=bandlimit)
                expected = np.tile(expected, 2)
                np.testing.assert_array_equal(result['mask'], np.broadcast_to(expected, result['mask'].shape))
                np.testing.assert_array_equal(result['weights'], result['mask'].astype(np.float32))
                self.assertFalse(result['values'][:, ~expected].any())

    def test_frame_zero_and_tail_use_exact_2048_hann_centers(self):
        wave = np.zeros(512 * 9 + 113, np.float32)
        wave[[0, 711, 2048, len(wave) - 1]] = [.2, -.1, .15, .3]
        frames = len(wave) // 512
        out = vr.hf_band_features(wave, wave * 0, 44100, signal_mask=np.ones(frames, bool))
        window = np.hanning(2048)
        frequencies = np.fft.rfftfreq(2048, 1 / 44100)
        band = (frequencies >= 6000) & (frequencies < 8000)
        for frame in range(frames):
            positions = np.arange(2048) + frame * 512 - 1024
            block = np.zeros(2048)
            inside = (positions >= 0) & (positions < len(wave))
            block[inside] = wave[positions[inside]]
            spectrum = np.fft.rfft(block * window)
            expected = 10 * np.log10(max(2 * np.sum(np.abs(spectrum[band]) ** 2)
                / (2048 * np.sum(window ** 2)), 1e-12))
            self.assertAlmostEqual(float(out['values'][frame, 0]), expected, places=5)

    def test_direct_hf_signal_matches_shared_minus_65_dbfs_default(self):
        for dbfs in (-64., -66.):
            wave = _sine(7000, amplitude=np.sqrt(2) * 10 ** (dbfs / 20))
            shared = waveform_features(wave, 44100)['signal_mask']
            independent = vr.hf_band_features(wave, wave * 0, 44100)['mask']
            np.testing.assert_array_equal(independent[:, 0], shared)
            self.assertEqual(bool(shared[3:-3].any()), dbfs > -65.)

    def test_invalid_signal_mask_waveform_rate_and_bandlimit_are_rejected(self):
        wave = _sine(7000)
        for kwargs in ({'signal_mask': np.ones(len(wave) // 512)},
                {'source_sample_rate': True}, {'source_bandlimit_hz': np.nan},
                {'source_bandlimit_hz': False}, {'hop_size': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                vr.hf_band_features(wave, wave, 44100, **kwargs)
        for bad in (wave[:-1], np.zeros((1, len(wave)), np.float32), np.array([np.nan], np.float32)):
            with self.assertRaises(ValueError):
                vr.hf_band_features(wave, bad, 44100)


class TestV3VRFeatures(unittest.TestCase):
    def test_analyzer_hf_values_quality_and_validity_cannot_change_vr_targets(self):
        first = fixture(seconds=.24)
        first['waveform'] = _sine(7000, amplitude=.1)
        first['vr_separator'] = TestVRSeparator(.9)
        second = deepcopy(first)
        second['observations'][:, 5:13] = np.nan
        second['quality_scores'][:, 5:13] = 0
        third = deepcopy(first)
        third['observations'][:, 5:9], third['observations'][:, 9:13] = 20., -120.
        third['valid_frames'] = np.broadcast_to(third['valid_frames'][:, None], third['observations'].shape).copy()
        third['valid_frames'][:, 5:13] = False
        outputs = [extract_features(**data) for data in (first, second, third)]
        for out in outputs[1:]:
            for key in ('acoustic_observations', 'acoustic_weights', 'physical_targets',
                    'physical_weights', 'onset', 'onset_features', 'oral_projection'):
                np.testing.assert_allclose(out[key], outputs[0][key], rtol=0, atol=0)
        self.assertTrue(outputs[0]['observation_mask'][:, 5:13].all())
        np.testing.assert_array_equal(outputs[0]['observation_quality'][:, 5:13], 1.)
        self.assertTrue(np.isnan(outputs[0]['observations'][:, 3:5]).all())

    def test_onset_contrast_and_glottal_polarity_follow_injected_vr(self):
        base = fixture(seconds=.24)
        base['waveform'] = _sine(7000, amplitude=.1)
        base['observations'][:, 2] = .5
        harmonic, noisy = deepcopy(base), deepcopy(base)
        harmonic['vr_separator'], noisy['vr_separator'] = TestVRSeparator(.95), TestVRSeparator(.05)
        high, low = extract_features(**harmonic), extract_features(**noisy)
        mask = high['onset_features_mask'][:, 2] & low['onset_features_mask'][:, 2]
        self.assertTrue(mask.any())
        self.assertGreater(float(high['onset_glottal_stiffness'][mask].mean()),
                           float(low['onset_glottal_stiffness'][mask].mean()))
        self.assertLess(float(high['onset_breathy_ratio'][mask].mean()),
                        float(low['onset_breathy_ratio'][mask].mean()))
        self.assertGreater(float(high['onset'][mask, 2].mean()), float(low['onset'][mask, 2].mean()))
        self.assertTrue((high['oral_polarity'][mask, 3] == 1).all())
        self.assertTrue((low['oral_polarity'][mask, 3] == -1).all())
        np.testing.assert_allclose(high['acoustic_observations'][:, 1:], high['observations'][:, 5:13])
        self.assertEqual(high['physical_targets'].shape[1], 32)

    def test_minimum_rms_and_observation_quality_are_independent_settings(self):
        base = fixture(seconds=.24)
        base['waveform'] *= .001
        base['quality_scores'][:] = .21
        low = extract_features(**base, minimum_rms_dbfs=-90., min_observation_quality=.2)
        high = extract_features(**base, minimum_rms_dbfs=-60., min_observation_quality=.2)
        strict = extract_features(**base, minimum_rms_dbfs=-90., min_observation_quality=.3)
        self.assertTrue(low['observation_mask'][:, 2].all())
        self.assertFalse(high['observation_mask'].any())
        self.assertFalse(strict['observation_mask'][:, 2].any())
        self.assertTrue(strict['observation_mask'][:, 5:13].all())
        np.testing.assert_array_equal(high['macro_env'], low['macro_env'])
        np.testing.assert_array_equal(high['dynamics'][:, 0], low['dynamics'][:, 0])
        for invalid in (True, np.nan, 1., -121.):
            with self.assertRaises(ValueError):
                waveform_features(base['waveform'], 44100, minimum_rms_dbfs=invalid)

    def test_default_is_real_provider_and_explicit_mock_never_calls_default(self):
        wave = _sine(7000, amplitude=.1)
        separator = KnownTracksSeparator(wave * .75)
        with mock.patch.object(vr, 'get_vr_separator', return_value=separator) as default:
            out = vr.extract_vr_hf(wave, 44100)
        default.assert_called_once_with()
        self.assertEqual(separator.calls, 1)
        with mock.patch.object(vr, 'get_vr_separator', side_effect=AssertionError('必须显式注入')):
            other = vr.extract_vr_hf(wave, 44100, vr_separator=separator)
        np.testing.assert_array_equal(other['values'], out['values'])

    def test_invalid_separator_outputs_never_become_training_labels(self):
        wave = _sine(7000, amplitude=.1)
        for tracks in ((wave[:-1], wave[:-1]), (wave, wave), (wave,),
                (wave, np.full_like(wave, np.nan))):
            separator = mock.Mock()
            separator.separate.return_value = tracks
            with self.subTest(length=len(tracks)), self.assertRaises(ValueError):
                vr.extract_vr_hf(wave, 44100, vr_separator=separator)
        with self.assertRaises(TypeError):
            vr.extract_vr_hf(wave, 44100, vr_separator=object())


class TestV3VRAudit(unittest.TestCase):
    def test_inspection_and_constructor_never_load_network_or_change_contract(self):
        import torch
        before = contract_hash()
        with mock.patch.object(torch, 'load', side_effect=AssertionError('doctor 不能加载权重')):
            audit = vr.inspect_vr_checkpoint()
            separator = vr.VRSeparator(device='auto')
        self.assertIsNone(separator._model)
        self.assertEqual(audit['config'], vr.VR_CONFIG)
        self.assertEqual(audit['files']['checkpoint']['path'], 'checkpoints/vr/model.pt')
        self.assertEqual(len(audit['files']['checkpoint']['sha256']), 64)
        self.assertEqual(before, contract_hash())
        original = separator.binding
        changed = separator.binding
        changed['files']['checkpoint']['sha256'] = '0' * 64
        self.assertEqual(separator.binding, original)
        self.assertEqual(len(vr.source_files()), 7)
        for path, digest in vr.source_files().items():
            self.assertFalse(Path(path).is_absolute())
            self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), digest)

    def test_doctor_reports_actual_sha_and_no_model_load(self):
        import torch
        from scripts.doctor import main
        with (mock.patch.object(torch, 'load', side_effect=AssertionError('doctor 不能加载模型')),
              redirect_stdout(io.StringIO())):
            result = main([])
        self.assertEqual(result['vr']['files']['checkpoint']['sha256'],
                         vr.inspect_vr_checkpoint()['files']['checkpoint']['sha256'])
        self.assertEqual(result['vr']['config']['sr'], 44100)

    def test_constructor_rejects_checkpoint_change_during_sha_audit(self):
        # 只模拟文件身份，不触碰真实模型；摘要期间替换文件不能留下错误 binding。
        before, changed = (1, 2, 3), (1, 4, 5)
        with (mock.patch.object(vr, 'inspect_vr_checkpoint', return_value={}),
              mock.patch.object(vr, '_identity', side_effect=[before, before, changed, before])):
            with self.assertRaisesRegex(RuntimeError, '变化'):
                vr.VRSeparator()

    def test_public_checkpoint_paths_device_and_wrong_rate_are_rejected(self):
        for checkpoint in ('H:/Chaosinger/v2/model.pt', '../v2/checkpoints/vr/model.pt'):
            with self.assertRaises(ValueError):
                vr.VRSeparator(checkpoint)
        for device in ('mps', 'cuda:x', None, True):
            with self.assertRaises(ValueError):
                vr.VRSeparator(device=device)
        separator = vr.VRSeparator()
        for wave, rate in ((np.zeros(512, np.float32), 48000), (np.zeros(512, np.int16), 44100)):
            with self.assertRaises(ValueError):
                separator.separate(wave, rate)
        self.assertIsNone(separator._model)


@unittest.skipUnless(os.environ.get('CHAOSINGER_RUN_REAL_VR') == '1',
                     '真实 VR 单独显式启用：CHAOSINGER_RUN_REAL_VR=1；本用例固定 CPU')
class TestV3VRRealCPU(unittest.TestCase):
    def test_real_checkpoint_distinguishes_harmonic_and_noise_without_gpu(self):
        import torch
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            # 220Hz 多谐波与同 RMS 白噪声分别输入，检测网络是否实际区分两类。
            # 该小门禁验证输出语义与声学行为，不替代真人歌声质量或生理标定。
            sr, count = 44100, 26460
            times = np.arange(count, dtype=np.float64) / sr
            harmonic = sum(np.sin(2 * np.pi * 220 * k * times) / k
                           for k in range(1, 81))
            noise = np.random.default_rng(20261209).normal(size=count)
            fade = np.minimum(1., np.minimum(np.arange(count), np.arange(count)[::-1]) / 1323.)
            waves = [np.asarray(values / np.sqrt(np.mean(values ** 2)) * .1 * fade, np.float32)
                     for values in (harmonic, noise)]
            separator = vr.VRSeparator(device='cpu')
            rng = torch.get_rng_state().clone()
            inputs = [wave.copy() for wave in waves]
            outputs = [separator.separate(wave, sr) for wave in waves]
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertFalse(separator._model.training)
            self.assertFalse(any(parameter.requires_grad for parameter in separator._model.parameters()))
            self.assertEqual(next(separator._model.parameters()).device.type, 'cpu')
            retained, residual = [], []
            for source, (pred, aper), original in zip(waves, outputs, inputs):
                np.testing.assert_array_equal(source, original)
                self.assertEqual(pred.shape, source.shape)
                np.testing.assert_allclose(pred + aper, source, rtol=2e-6, atol=2e-7)
                center = slice(2205, -2205)
                energy = np.mean(source[center].astype(np.float64) ** 2)
                retained.append(float(np.mean(pred[center].astype(np.float64) ** 2) / energy))
                residual.append(float(np.mean(aper[center].astype(np.float64) ** 2) / energy))
            print(json.dumps({'real_vr_cpu': {'harmonic_retained': retained[0],
                'noise_retained_as_harmonic': retained[1], 'harmonic_residual': residual[0],
                'noise_residual': residual[1],
                'checkpoint_sha256': separator.binding['files']['checkpoint']['sha256']}}, ensure_ascii=False))
            self.assertGreater(retained[0], retained[1] * 2)
            self.assertGreater(residual[1], residual[0])
        finally:
            torch.set_num_threads(old_threads)


if __name__ == '__main__':
    unittest.main(verbosity=2)
