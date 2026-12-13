"""H.3 指标验收：真实合成音频、真实状态契约、掩码与 JSON 聚合。

不加载模型、不训练、不下载依赖；合成信号有已知的谐波比和共振带能量，
用于独立核验指标的物理含义。运行：
    ./env/Scripts/python.exe -B -m unittest test.test_v3_h_metrics -v
"""
from copy import deepcopy
import json
import math
import unittest
from unittest.mock import patch

import torch

from basics.contract import (STATE_DIM, STATE_FIELDS, STATE_INDEX, decode_state,
                             encode_state)
from training.physical_metrics import (aggregate_physical_metrics,
    aggregate_state_physical_metrics, metric_scalars, state_physical_metrics,
    waveform_physical_metrics)


SR = 44100
HOP = 512
# 4096 点谱上恰好 20 bin，周期为 204.8 样点；比整数 lag 更能检验插值。
F0 = SR * 20 / 4096
WAVE_NAMES = ('lf_cycle_coh', 'pvr_2_4p5k_db', 'pvr_4p5_10k_db', 'h1_h2_db', 'sf_db')


def harmonic_case(frames=64, *, coefficients=(.2, .1, .05, .025), f0=F0, sample_rate=SR):
    """四个互不重叠的谐波分别落在 H1/H2、歌手共振带和高频延伸带。"""
    phase = torch.arange(frames * HOP, dtype=torch.float64) * (2 * math.pi * f0 / sample_rate)
    wave = sum(amplitude * torch.sin(index * phase)
               for amplitude, index in zip(coefficients, (1, 2, 14, 28)))[None]
    pitch = torch.full((1, frames), f0, dtype=torch.float64)
    visible = torch.ones((1, frames), dtype=torch.bool)
    return wave, pitch, visible, visible.clone()


def timbre_case(frames=96):
    """GT 推响度时同时加强 H2 与共振带；预测只推音量，作为耦合退化反例。"""
    phase = torch.arange(frames * HOP, dtype=torch.float64) * (2 * math.pi * F0 / SR)
    soft = torch.sin(phase) + .1 * torch.sin(2 * phase) + .03 * torch.sin(14 * phase) + .01 * torch.sin(28 * phase)
    loud = torch.sin(phase) + torch.sin(2 * phase) + .6 * torch.sin(14 * phase) + .25 * torch.sin(28 * phase)
    middle = frames // 2
    levels = torch.cat((torch.linspace(.02, .06, middle, dtype=torch.float64),
                        torch.linspace(.12, .24, frames - middle, dtype=torch.float64))).repeat_interleave(HOP)
    target = torch.where(torch.arange(frames * HOP) < middle * HOP, soft, loud) * levels
    prediction = soft * levels
    visible = torch.ones((1, frames), dtype=torch.bool)
    return prediction[None], target[None], torch.full((1, frames), F0, dtype=torch.float64), visible, visible.clone()


def state_case(frames=8, *, offset=0., waveform=True):
    """按当前 32 维契约构造已知物理值，而非把编码值当作 dB 或接触商。"""
    values = {field.name: torch.full((1, frames), field.neutral) for field in STATE_FIELDS}
    rms = torch.linspace(.01, .08, frames)[None]
    values.update(voiced=torch.ones((1, frames), dtype=torch.bool),
                  f0=torch.full((1, frames), F0), dyn_log_rms=rms.log(),
                  egg_contact_quotient=torch.linspace(.2, .8, frames)[None],
                  dyn_sf_ring=torch.linspace(-40., -12., frames)[None])
    for index in range(4):
        values[f'hf_harmonic_db_{index}'] = torch.linspace(-65. + index, -25. + index, frames)[None]
        values[f'hf_aperiodic_db_{index}'] = torch.linspace(-85. + index, -60. + index, frames)[None]
    expected = encode_state(values)
    predicted_values = {name: value.clone() for name, value in values.items()}
    predicted_values['dyn_sf_ring'] += offset
    predicted_values['egg_contact_quotient'] += .025
    predicted = encode_state(predicted_values)
    batch = {'state_target': expected, 'state_weight': torch.ones_like(expected),
             'frame_mask': torch.ones((1, frames), dtype=torch.bool),
             'voiced': values['voiced'], 'uid': ['known_physical_sample']}
    if waveform:
        # 仅用于已知 RMS 分层；状态指标不把这条常值 hop 波形当作歌声预测。
        batch['waveform'] = rms.repeat_interleave(HOP, 1).double()
        batch['hop_size'] = torch.tensor([HOP])
    return {'state': predicted}, batch, values


class MetricsCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def assert_json(self, result):
        # 严格 JSON 不允许 NaN/Inf；往返不应丢失精度或返回 Tensor。
        self.assertEqual(result, json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False)))

    def assert_no_wave_values(self, result, side):
        for group in ('all', 'soft', 'loud'):
            for name in WAVE_NAMES:
                self.assertIsNone(result[side][group][name])
                self.assertEqual(result['metric_counts'][side][group][name], 0)
        self.assertIsNone(result[side]['h1_h2_soft_to_loud_delta_db'])
        self.assertIsNone(result[side]['sf_soft_to_loud_delta_db'])


class WaveformPhysicalMetricsTests(MetricsCase):
    def test_known_harmonic_ratios_and_full_spectrum_sf_scale(self):
        wave, pitch, voiced, mask = harmonic_case()
        result = waveform_physical_metrics(wave, wave, pitch, voiced, mask)
        self.assert_json(result)
        self.assertGreater(result['gt']['all']['lf_cycle_coh'], .998)
        self.assertAlmostEqual(result['gt']['all']['h1_h2_db'], 20 * math.log10(2), places=5)
        expected_sf = 10 * math.log10(.05 ** 2 / sum(x * x for x in (.2, .1, .05, .025)))
        self.assertAlmostEqual(result['gt']['all']['sf_db'], expected_sf, places=5)
        for name in WAVE_NAMES:
            self.assertEqual(result['pred']['all'][name], result['gt']['all'][name])
            self.assertEqual(result['paired_counts']['all'][name], result['metric_counts']['gt']['all'][name])
            self.assertGreater(result['metric_counts']['gt']['all'][name], 40)

    def test_subsample_period_stays_coherent(self):
        # 40.5 样点的真实周期：整数 lag 偏差足以让该正弦相关度跌破 .999。
        wave, pitch, voiced, mask = harmonic_case(f0=SR / 40.5, coefficients=(.2, 0., 0., 0.))
        result = waveform_physical_metrics(None, wave, pitch, voiced, mask)
        rounded_correlation = math.cos(2 * math.pi * .5 / 40.5)
        self.assertLess(rounded_correlation, .999)
        self.assertGreater(result['gt']['all']['lf_cycle_coh'], .999)

    def test_noise_degrades_low_cycle_coherence_and_both_pvr_bands(self):
        wave, pitch, voiced, mask = harmonic_case()
        # PVR 对整个频带的全部谐波取均值，因此需要完整梳状谱。只有四条
        # 稀疏谱线时，其余谐波峰/谷都在数值截底，不能代表清晰歌声音色。
        phase = torch.arange(wave.shape[-1], dtype=wave.dtype) * (2 * math.pi * F0 / SR)
        wave = sum(.2 / index ** .65 * torch.sin(index * phase) for index in range(1, 47))[None]
        noise = torch.randn(wave.shape, generator=torch.Generator().manual_seed(20261210), dtype=wave.dtype) * .08
        result = waveform_physical_metrics(wave + noise, wave, pitch, voiced, mask)
        self.assertLess(result['pred']['all']['lf_cycle_coh'], result['gt']['all']['lf_cycle_coh'] - .005)
        for name in ('pvr_2_4p5k_db', 'pvr_4p5_10k_db'):
            self.assertLess(result['pred']['all'][name], result['gt']['all'][name] - 5)

    def test_real_timbre_coupling_is_distinct_from_linear_volume(self):
        prediction, target, pitch, voiced, mask = timbre_case()
        result = waveform_physical_metrics(prediction, target, pitch, voiced, mask)
        self.assertLess(result['gt']['h1_h2_soft_to_loud_delta_db'], -18)
        self.assertGreater(result['gt']['sf_soft_to_loud_delta_db'], 18)
        self.assertAlmostEqual(result['pred']['h1_h2_soft_to_loud_delta_db'], 0., delta=.2)
        self.assertAlmostEqual(result['pred']['sf_soft_to_loud_delta_db'], 0., delta=.2)
        self.assertEqual(result['delta_counts']['gt']['h1_h2_soft_to_loud_delta_db'], 1)

    def test_none_prediction_keeps_gt_and_explicit_unavailability(self):
        wave, pitch, voiced, mask = harmonic_case()
        result = waveform_physical_metrics(None, wave, pitch, voiced, mask)
        self.assertEqual(result['available'], {'pred': False, 'gt': True})
        self.assertEqual(result['counts']['pred_available_samples'], 0)
        self.assert_no_wave_values(result, 'pred')
        self.assertIsNotNone(result['gt']['all']['h1_h2_db'])
        self.assert_json(result)

    def test_batch_strata_are_per_utterance_gt_not_prediction_or_batch(self):
        wave, pitch, voiced, mask = harmonic_case()
        target = torch.cat((wave, wave * 20), 0)
        prediction = target.flip(0)
        result = waveform_physical_metrics(prediction, target, pitch.repeat(2, 1), voiced.repeat(2, 1), mask.repeat(2, 1))
        rms = target.reshape(2, -1, HOP).square().mean(-1).sqrt()
        for index, sample in enumerate(result['samples']):
            q25, q75 = torch.quantile(rms[index], torch.tensor([.25, .75], dtype=rms.dtype))
            self.assertEqual(sample['thresholds'], {'p25_rms': float(q25), 'p75_rms': float(q75)})
            self.assertEqual(sample['counts']['soft'], int((rms[index] <= q25).sum()))
            self.assertEqual(sample['counts']['loud'], int((rms[index] >= q75).sum()))
        singles = [waveform_physical_metrics(prediction[i:i+1], target[i:i+1], pitch, voiced, mask) for i in range(2)]
        self.assertEqual(result, aggregate_physical_metrics(singles))

    def test_nan_padding_readonly_context_and_unvoiced_cannot_leak(self):
        wave, pitch, voiced, mask = harmonic_case(frames=96)
        mask[:, :12] = False
        mask[:, -6:] = False
        mask[:, 46:48] = False
        voiced[:, 70:72] = False
        baseline = waveform_physical_metrics(wave, wave, pitch, voiced, mask)
        excluded = ~(mask & voiced)
        corrupt = wave.clone().reshape(1, -1, HOP)
        corrupt[excluded] = float('nan')
        corrupt = corrupt.reshape_as(wave)
        corrupt_pitch = pitch.clone()
        corrupt_pitch[excluded] = float('nan')
        result = waveform_physical_metrics(corrupt, corrupt, corrupt_pitch, voiced, mask)
        self.assertEqual(result, baseline)
        expected_rms = wave.reshape(1, -1, HOP).square().mean(-1).sqrt()[mask & voiced]
        self.assertEqual(result['samples'][0]['thresholds']['p25_rms'], float(torch.quantile(expected_rms, .25)))
        self.assertEqual(result['counts']['all'], int((mask & voiced).sum()))
        self.assert_json(result)

    def test_full_window_support_rejects_isolated_voiced_frames(self):
        wave, pitch, voiced, mask = harmonic_case(frames=32)
        mask[:] = False
        mask[:, ::4] = True
        result = waveform_physical_metrics(wave, wave, pitch, voiced, mask)
        self.assertEqual(result['counts']['all'], 8)
        self.assert_no_wave_values(result, 'gt')
        self.assert_no_wave_values(result, 'pred')

    def test_silence_all_padding_and_empty_time_have_no_fabricated_values(self):
        wave, pitch, voiced, mask = harmonic_case(frames=16)
        for label, target, selected, valid in (
                ('silent_voiced', torch.zeros_like(wave), voiced, mask),
                ('silent_unvoiced', torch.zeros_like(wave), ~voiced, mask),
                ('nan_padding', torch.full_like(wave, float('nan')), voiced, ~mask),
                ('empty_time', wave[:, :0], voiced[:, :0], mask[:, :0])):
            with self.subTest(label=label):
                p = pitch[:, :valid.shape[1]]
                result = waveform_physical_metrics(target, target, p, selected, valid)
                self.assert_no_wave_values(result, 'gt')
                self.assert_no_wave_values(result, 'pred')
                if label != 'silent_voiced':
                    self.assertIsNone(result['samples'][0]['thresholds']['p25_rms'])
                else:
                    # 相同 RMS 两组允许重叠，但零能量并不定义相干度或 dB 比值。
                    self.assertEqual(result['counts']['soft'], 16)
                    self.assertEqual(result['counts']['loud'], 16)
                self.assert_json(result)

    def test_invalid_gt_f0_and_prediction_voicing_keep_honest_counts(self):
        wave, pitch, voiced, mask = harmonic_case()
        for bad in (0., 39., float('nan'), float('inf')):
            with self.subTest(f0=bad):
                result = waveform_physical_metrics(None, wave, torch.full_like(pitch, bad), voiced, mask)
                self.assertGreater(result['counts']['all'], 0)
                self.assert_no_wave_values(result, 'gt')
        result = waveform_physical_metrics(wave, wave, pitch, voiced, mask, predicted_voiced=~voiced)
        self.assertTrue(result['available']['pred'])
        self.assert_no_wave_values(result, 'pred')
        self.assertGreater(result['metric_counts']['gt']['all']['lf_cycle_coh'], 0)
        self.assertEqual(result['paired_counts']['all']['lf_cycle_coh'], 0)

    def test_prediction_uses_own_f0_and_paired_gt_matches_intersection(self):
        wave, pitch, voiced, mask = harmonic_case()
        pred_voiced = voiced.clone()
        pred_voiced[:, :32] = False
        correct = waveform_physical_metrics(wave, wave, pitch, voiced, mask, predicted_voiced=pred_voiced)
        wrong = waveform_physical_metrics(wave, wave, pitch, voiced, mask, predicted_f0=pitch * 1.25, predicted_voiced=pred_voiced)
        self.assertEqual(correct['gt'], wrong['gt'])
        self.assertLess(wrong['pred']['all']['lf_cycle_coh'], correct['pred']['all']['lf_cycle_coh'] - .2)
        self.assertLess(correct['paired_counts']['all']['lf_cycle_coh'], correct['metric_counts']['gt']['all']['lf_cycle_coh'])
        self.assertEqual(correct['paired_counts']['all']['lf_cycle_coh'], correct['metric_counts']['pred']['all']['lf_cycle_coh'])

    def test_low_sample_rate_does_not_report_partial_high_band(self):
        wave, pitch, voiced, mask = harmonic_case(sample_rate=16000, f0=200., coefficients=(.2, .1, .05, .025))
        result = waveform_physical_metrics(None, wave, pitch, voiced, mask, sample_rate=16000)
        self.assertIsNone(result['gt']['all']['pvr_4p5_10k_db'])
        self.assertEqual(result['metric_counts']['gt']['all']['pvr_4p5_10k_db'], 0)
        self.assertIsNotNone(result['gt']['all']['sf_db'])

    def test_chunk_boundaries_do_not_change_whole_phrase_quantiles_or_metrics(self):
        wave, pitch, voiced, mask = harmonic_case(frames=131)
        baseline = waveform_physical_metrics(None, wave, pitch, voiced, mask)
        with patch('training.physical_metrics._CHUNK', 17):
            small_chunks = waveform_physical_metrics(None, wave, pitch, voiced, mask)
        self.assertEqual(baseline, small_chunks)

    def test_shape_dtype_and_grid_errors_never_broadcast(self):
        wave, pitch, voiced, mask = harmonic_case(frames=16)
        bad_cases = ((wave[:, :-1], wave, pitch, voiced, mask),
                     (wave, wave, pitch[:, :1], voiced, mask),
                     (wave, wave, pitch, voiced.float(), mask),
                     (wave, wave, pitch, voiced, mask.float()),
                     (wave[0], wave, pitch, voiced, mask))
        for args in bad_cases:
            with self.subTest(shapes=[tuple(x.shape) for x in args]), self.assertRaises(ValueError):
                waveform_physical_metrics(*args)
        for options in ({'hop': 0}, {'hop': True}, {'sample_rate': float('nan')}, {'sample_rate': 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                waveform_physical_metrics(wave, wave, pitch, voiced, mask, **options)

    def test_validation_does_not_change_inputs_rng_or_build_gradients(self):
        wave, pitch, voiced, mask = harmonic_case()
        wave.requires_grad_()
        old = wave.detach().clone()
        rng = torch.get_rng_state().clone()
        result = waveform_physical_metrics(wave, wave, pitch, voiced, mask)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertTrue(torch.equal(wave.detach(), old))
        self.assertIsNone(wave.grad)
        self.assert_json(result)

    @unittest.skipUnless(torch.cuda.is_available(), '当前没有 CUDA，不能验证设备传输')
    def test_cuda_half_input_matches_same_quantized_cpu_input(self):
        wave, pitch, voiced, mask = harmonic_case()
        wave, pitch = wave.half(), pitch.float()
        expected = waveform_physical_metrics(wave, wave, pitch, voiced, mask)
        result = waveform_physical_metrics(wave.cuda(), wave.cuda(), pitch.cuda(), voiced.cuda(), mask.cuda())
        self.assertEqual(expected, result)


class StatePhysicalMetricsTests(MetricsCase):
    def test_partial_last_hop_never_moves_rms_quartiles(self):
        output, batch, _ = state_case()
        expected = state_physical_metrics(output, batch)
        # 旧缓存保留不满一帧的录音尾数。余样长度恰好整除帧数时，
        # 按总长反推 hop 会悄悄移动每一帧的切点，强弱分层也随之漂移。
        tail = batch['waveform'].new_full((1, 32), 10.)
        batch['waveform'] = torch.cat((batch['waveform'], tail), dim=1)
        for declared in (True, False):
            if not declared:
                del batch['hop_size']
            with self.subTest(declared=declared):
                self.assertEqual(state_physical_metrics(output, batch), expected)
        # 允许的只是最后一个不完整 hop，多出完整一帧仍是时轴错误。
        batch['waveform'] = torch.cat((batch['waveform'], tail.repeat(1, 15)), dim=1)
        with self.assertRaises(ValueError):
            state_physical_metrics(output, batch)

    def test_unknown_voicing_cannot_enter_rms_or_axis_counts(self):
        output, batch, _ = state_case()
        batch['voiced_mask'] = batch['frame_mask'].clone()
        batch['voiced_mask'][:, :2] = False
        batch['state_weight'][:, :2] = float('nan')
        expected = state_physical_metrics(output, {**batch, 'voiced': batch['voiced_mask']})
        self.assertEqual(state_physical_metrics(output, batch), expected)
        # 未传独立清浊轨迹时，正无穷也会通过 >= 0.5，不能让它成为有声真值。
        del batch['voiced']
        batch['state_target'][:, 2, STATE_INDEX['voiced']] = float('inf')
        result = state_physical_metrics(output, batch)
        self.assertEqual(result['counts']['all'], 5)
        self.assertEqual(result['paired_counts']['all']['dyn_sf_ring'], 5)
        self.assert_json(result)

    def test_real_collate_batch_has_per_sentence_thresholds_and_no_padding_leak(self):
        from training.v3_data import collate_v3

        fixtures = [state_case(frames=8), state_case(frames=12)]
        fixtures[1][1]['waveform'] *= 20
        items, individual = [], []
        for index, (output, batch, _) in enumerate(fixtures):
            batch['uid'] = [f'collated_sentence_{index}']
            individual.append(state_physical_metrics(output, batch))
            items.append({key: value[0] for key, value in batch.items()})
        batch = collate_v3(items)
        prediction = torch.full_like(batch['state_target'], float('nan'))
        for index, (output, _, _) in enumerate(fixtures):
            prediction[index, :output['state'].shape[1]] = output['state'][0]
        excluded = ~batch['frame_mask']
        batch['state_target'][excluded] = float('nan')
        batch['state_weight'][excluded] = float('nan')
        batch['waveform'].reshape(2, -1, HOP)[excluded] = float('nan')
        result = state_physical_metrics({'state': prediction}, batch)
        self.assertEqual(result, aggregate_state_physical_metrics(individual))
        self.assertGreater(result['samples'][1]['thresholds']['p25_rms'],
                           result['samples'][0]['thresholds']['p75_rms'])
        self.assert_json(result)

    def test_decodes_physical_units_and_gt_waveform_rms_strata(self):
        output, batch, _ = state_case(offset=2.)
        # 故意反转状态 RMS 与预测 RMS，分层仍只能使用 GT 波形。
        batch['state_target'][..., STATE_INDEX['dyn_log_rms']] = batch['state_target'][..., STATE_INDEX['dyn_log_rms']].flip(1)
        output['state'][..., STATE_INDEX['dyn_log_rms']] = 1.
        result = state_physical_metrics(output, batch)
        self.assert_json(result)
        self.assertFalse(result['waveform_available'])
        self.assertNotIn('sf_db', result['pred']['all'])
        self.assertEqual(result['counts']['soft'], 2)
        self.assertEqual(result['counts']['loud'], 2)
        decoded = decode_state(batch['state_target'])
        for name in ('egg_contact_quotient', 'dyn_sf_ring', 'hf_harmonic_db_0', 'hf_aperiodic_db_3'):
            self.assertAlmostEqual(result['gt']['all'][name], float(decoded[name].double().mean()), places=7)
            self.assertEqual(result['metric_counts']['gt']['all'][name], 8)
        self.assertAlmostEqual(result['pred']['all']['dyn_sf_ring'] - result['gt']['all']['dyn_sf_ring'], 2., places=4)
        self.assertGreater(result['gt']['dyn_sf_ring_soft_to_loud_delta_db'], 20)
        self.assertEqual(result['samples'][0]['rms_source'], 'target_waveform_hop_rms')
        self.assertEqual(result['samples'][0]['uid'], batch['uid'][0])

    def test_without_waveform_uses_only_weighted_gt_rms_not_neutral_or_prediction(self):
        output, batch, _ = state_case(waveform=False)
        output['state'][..., STATE_INDEX['dyn_log_rms']] = -1.
        index = STATE_INDEX['dyn_log_rms']
        batch['state_weight'][:, :2, index] = 0.
        batch['state_target'][:, :2, index] = float('nan')
        result = state_physical_metrics(output, batch)
        self.assertEqual(result['counts']['all'], 6)
        decoded = decode_state(batch['state_target'])['dyn_log_rms'][:, 2:].double().exp()
        self.assertAlmostEqual(result['samples'][0]['thresholds']['p25_rms'], float(torch.quantile(decoded, .25)), places=12)
        self.assertEqual(result['samples'][0]['rms_source'], 'decoded_target_dyn_log_rms_cached_40ms')
        batch['state_weight'][..., index] = 0.
        missing = state_physical_metrics(output, batch)
        self.assertEqual(missing['counts']['all'], 0)
        self.assertIsNone(missing['gt']['all']['egg_contact_quotient'])
        self.assertIsNone(missing['samples'][0]['thresholds']['p25_rms'])
        self.assert_json(missing)

    def test_loss_audio_axis_masks_and_nan_padding_are_isolated(self):
        output, batch, _ = state_case(frames=12)
        batch['loss_frame_mask'] = batch['frame_mask'].clone()
        batch['loss_frame_mask'][:, :2] = False
        batch['audio_frame_mask'] = batch['frame_mask'].clone()
        batch['audio_frame_mask'][:, 6] = False
        batch['frame_mask'][:, -2:] = False
        batch['voiced'][:, 8] = False
        batch['state_mask'] = torch.ones_like(batch['state_target'], dtype=torch.bool)
        axis = STATE_INDEX['egg_contact_quotient']
        batch['state_weight'][:, 3, axis] = 0.
        batch['state_mask'][:, 4, axis] = False
        baseline = state_physical_metrics(output, batch)
        excluded = ~(batch['frame_mask'] & batch['loss_frame_mask'] & batch['audio_frame_mask'] & batch['voiced'])
        for key in ('state_target', 'state_weight'):
            batch[key][excluded] = float('nan')
        output['state'][excluded] = float('nan')
        batch['waveform'].reshape(1, -1, HOP)[excluded] = float('nan')
        batch['state_target'][:, 3:5, axis] = float('nan')
        output['state'][:, 3:5, axis] = float('nan')
        result = state_physical_metrics(output, batch)
        self.assertEqual(baseline, result)
        self.assertEqual(result['metric_counts']['gt']['all']['egg_contact_quotient'], result['counts']['all'] - 2)
        self.assert_json(result)

    def test_nonfinite_axis_gt_is_not_filled_with_finite_prediction(self):
        output, batch, _ = state_case()
        axis = STATE_INDEX['dyn_sf_ring']
        batch['state_target'][:, 3, axis] = float('nan')
        result = state_physical_metrics(output, batch)
        self.assertEqual(result['metric_counts']['pred']['all']['dyn_sf_ring'], 7)
        self.assertEqual(result['metric_counts']['gt']['all']['dyn_sf_ring'], 7)
        self.assertEqual(result['paired_counts']['all']['dyn_sf_ring'], 7)
        output['state'][:, 4, axis] = float('nan')
        changed = state_physical_metrics(output, batch)
        self.assertEqual(changed['metric_counts']['pred']['all']['dyn_sf_ring'], 6)
        self.assertEqual(changed['metric_counts']['gt']['all']['dyn_sf_ring'], 7)
        self.assertEqual(changed['paired_counts']['all']['dyn_sf_ring'], 6)
        self.assert_json(changed)

    def test_voiced_fallback_requires_real_gt_axis_weight(self):
        output, batch, _ = state_case()
        del batch['voiced']
        index = STATE_INDEX['voiced']
        batch['state_target'][:, 0, index] = -1.
        batch['state_weight'][:, 1, index] = 0.
        result = state_physical_metrics(output, batch)
        self.assertEqual(result['counts']['all'], 6)
        self.assertEqual(result['metric_counts']['gt']['all']['egg_contact_quotient'], 6)

    def test_gt_only_state_and_zero_quality_keep_none_and_counts(self):
        _, batch, _ = state_case()
        result = state_physical_metrics({}, batch)
        self.assertFalse(result['available']['pred'])
        self.assertIsNone(result['pred']['all']['dyn_sf_ring'])
        self.assertEqual(result['paired_counts']['all']['dyn_sf_ring'], 0)
        self.assertEqual(result['metric_counts']['gt']['all']['dyn_sf_ring'], 8)
        batch['state_weight'].zero_()
        result = state_physical_metrics({'code': batch['state_target'].clone()}, batch)
        self.assertTrue(result['available']['pred'])
        self.assertEqual(result['counts']['all'], 8)
        self.assertIsNone(result['gt']['all']['dyn_sf_ring'])
        self.assertIsNone(result['pred']['all']['dyn_sf_ring'])
        self.assert_json(result)

    def test_state_contract_shapes_and_supported_quality_are_checked(self):
        output, batch, _ = state_case()
        with self.assertRaises(ValueError):
            state_physical_metrics({'state': output['state'][..., :19]}, batch)
        for bad in (-1., float('nan'), float('inf')):
            broken = deepcopy(batch)
            broken['state_weight'][:, 2, STATE_INDEX['dyn_sf_ring']] = bad
            with self.subTest(weight=bad), self.assertRaises(ValueError):
                state_physical_metrics(output, broken)
        broken = deepcopy(batch)
        broken['audio_frame_mask'] = torch.ones(1, 1, dtype=torch.bool)
        with self.assertRaises(ValueError):
            state_physical_metrics(output, broken)
        broken = deepcopy(batch)
        broken['waveform'] = broken['waveform'][:, :-1]
        with self.assertRaises(ValueError):
            state_physical_metrics(output, broken)


class PhysicalAggregationTests(MetricsCase):
    def test_coupling_delta_is_utterance_mean_not_difference_of_pooled_groups(self):
        records = []
        for frames, low, high in ((8, -40., -12.), (24, -60., 0.)):
            output, batch, _ = state_case(frames=frames)
            axis = STATE_INDEX['dyn_sf_ring']
            batch['state_target'][..., axis] = 2 * (torch.linspace(low, high, frames) + 80) / 120 - 1
            output['state'][..., axis] = batch['state_target'][..., axis]
            records.append(state_physical_metrics(output, batch))
        result = aggregate_state_physical_metrics(records)
        name = 'dyn_sf_ring_soft_to_loud_delta_db'
        expected = sum(record['gt'][name] for record in records) / 2
        self.assertEqual(result['gt'][name], expected)
        self.assertEqual(result['delta_counts']['gt'][name], 2)
        pooled_difference = result['gt']['loud']['dyn_sf_ring'] - result['gt']['soft']['dyn_sf_ring']
        self.assertGreater(abs(result['gt'][name] - pooled_difference), 1.)

    def test_mixed_waveform_availability_preserves_same_sample_gt_pairing(self):
        wave, pitch, voiced, mask = harmonic_case()
        other, _, _, _ = harmonic_case(coefficients=(.2, .02, .01, .005))
        present = waveform_physical_metrics(wave, wave, pitch, voiced, mask)
        absent = waveform_physical_metrics(None, other, pitch, voiced, mask)
        result = aggregate_physical_metrics([present, absent])
        self.assertEqual(result['counts']['samples'], 2)
        self.assertEqual(result['counts']['pred_available_samples'], 1)
        self.assertEqual(result['metric_counts']['gt']['all']['h1_h2_db'],
                         2 * result['metric_counts']['pred']['all']['h1_h2_db'])
        self.assertEqual(result['paired']['gt']['all']['h1_h2_db'], present['gt']['all']['h1_h2_db'])
        self.assertGreater(result['gt']['all']['h1_h2_db'], result['paired']['gt']['all']['h1_h2_db'] + 5)
        self.assertEqual(result['delta_counts']['pred']['h1_h2_soft_to_loud_delta_db'], 1)
        self.assertEqual(result['delta_counts']['gt']['h1_h2_soft_to_loud_delta_db'], 2)
        self.assert_json(result)
        again = aggregate_physical_metrics([json.loads(json.dumps(result, allow_nan=False))])
        self.assertEqual(result, again)
        # 合并不得写回调用方的旧记录。
        again['samples'][0]['counts']['all'] = 0
        self.assertEqual(present['samples'][0]['counts']['all'], 64)

    def test_state_frame_means_are_count_weighted_not_batch_means(self):
        records = []
        for frames, sf in ((8, -40.), (16, -10.)):
            output, batch, _ = state_case(frames=frames)
            field = STATE_INDEX['dyn_sf_ring']
            # 固定物理 SF 转回编码；两句长度不同，汇总必须按真实帧数计权。
            batch['state_target'][..., field] = 2 * (sf + 80) / 120 - 1
            output['state'][..., field] = batch['state_target'][..., field]
            records.append(state_physical_metrics(output, batch))
        result = aggregate_state_physical_metrics(records)
        self.assertAlmostEqual(result['gt']['all']['dyn_sf_ring'], -20., places=4)
        self.assertEqual(result['metric_counts']['gt']['all']['dyn_sf_ring'], 24)
        self.assertEqual(result['counts']['samples'], 2)
        self.assertEqual(result, aggregate_state_physical_metrics([aggregate_state_physical_metrics(records[:1]), records[1]]))
        self.assert_json(result)

    def test_deltas_require_two_groups_in_same_sentence_not_cross_sentence(self):
        records = []
        for keep in (slice(0, 2), slice(6, 8)):
            output, batch, _ = state_case()
            axis = STATE_INDEX['dyn_sf_ring']
            batch['state_weight'][..., axis] = 0.
            batch['state_weight'][:, keep, axis] = 1.
            records.append(state_physical_metrics(output, batch))
        result = aggregate_state_physical_metrics(records)
        self.assertIsNotNone(result['gt']['soft']['dyn_sf_ring'])
        self.assertIsNotNone(result['gt']['loud']['dyn_sf_ring'])
        self.assertIsNone(result['gt']['dyn_sf_ring_soft_to_loud_delta_db'])
        self.assertEqual(result['delta_counts']['gt']['dyn_sf_ring_soft_to_loud_delta_db'], 0)

    def test_empty_aggregations_and_tb_have_no_fake_measurements(self):
        for aggregate in (aggregate_physical_metrics, aggregate_state_physical_metrics):
            result = aggregate([])
            self.assertEqual(result['counts']['samples'], 0)
            self.assertFalse(result['available']['pred'])
            self.assertTrue(all(value is None for value in result['gt']['all'].values()))
            self.assert_json(result)
            scalars = metric_scalars(result)
            self.assertEqual(scalars['counts/samples'], 0.)
            self.assertNotIn('gt/all/h1_h2_db', scalars)
            self.assertNotIn('gt/all/dyn_sf_ring', scalars)

    def test_tb_flattens_only_summary_finite_scalars_with_stable_names(self):
        output, batch, _ = state_case()
        result = state_physical_metrics(output, batch)
        scalars = metric_scalars(result)
        self.assertIn('pred/soft/egg_contact_quotient', scalars)
        self.assertIn('gt/dyn_sf_ring_soft_to_loud_delta_db', scalars)
        self.assertIn('metric_counts/gt/loud/dyn_sf_ring', scalars)
        self.assertIn('paired/gt/all/hf_harmonic_db_0', scalars)
        self.assertTrue(all(type(value) is float and math.isfinite(value) for value in scalars.values()))
        self.assertFalse(any(key.startswith(('samples/', 'definitions/', 'schema_version', 'kind')) for key in scalars))
        # 即使外部补充不可用值，也不能把 NaN/None 写入 TensorBoard。
        result['pred']['all']['external_nan'] = float('nan')
        result['gt']['all']['external_none'] = None
        self.assertNotIn('pred/all/external_nan', metric_scalars(result))
        self.assertNotIn('gt/all/external_none', metric_scalars(result))

    def test_aggregation_rejects_mixed_kinds_and_different_spectral_grids(self):
        output, batch, _ = state_case()
        state = state_physical_metrics(output, batch)
        with self.assertRaises(ValueError):
            aggregate_physical_metrics([state])
        wave, pitch, voiced, mask = harmonic_case(frames=16)
        waveform = waveform_physical_metrics(None, wave, pitch, voiced, mask)
        with self.assertRaises(ValueError):
            aggregate_state_physical_metrics([waveform])
        changed = deepcopy(waveform)
        changed['definitions']['sample_rate'] = 48000.
        with self.assertRaises(ValueError):
            aggregate_physical_metrics([waveform, changed])
        changed = deepcopy(waveform)
        changed['samples'][0]['statistics']['gt']['all']['h1_h2_db']['sum'] = float('nan')
        with self.assertRaises(ValueError):
            aggregate_physical_metrics([changed])


if __name__ == '__main__':
    unittest.main()
