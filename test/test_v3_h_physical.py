"""H.2 专项门禁：11 维差分、合成滑腔及只读前窗零泄漏。

本模块验收数值、掩码与 VJP；完整回归与云端同步由主代理统筹，严禁正式长训。
所有夹具只在内存中构造，不安装依赖、不写缓存/权重/工程报告。
运行：./env/Scripts/python.exe -B -X utf8 -m unittest test.test_v3_h_physical -v
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

import torch

from basics.config import Config
from basics.contract import (STATE_DIM, STATE_INDEX, HF_HARMONIC_NAMES,
                             HF_APERIODIC_NAMES, contract_hash, ONNX_INTERFACE)
from training.physical_objective import (state_coupling_difference_loss,
                                         supervised_objectives)


# 独立列举规格中的具名轴，避免测试直接复用被测函数的内部轴清单。
COUPLING_NAMES = ('egg_contact_quotient', 'dyn_log_rms', 'dyn_sf_ring',
                  *HF_HARMONIC_NAMES, *HF_APERIODIC_NAMES)
COUPLING_AXES = [STATE_INDEX[name] for name in COUPLING_NAMES]


def objective_fixture(frames=101, *, device='cpu'):
    """默认只提供时轴，测试显式启用监督质量；未知标签不自动补成真值。"""
    config = Config()
    mask = torch.ones(1, frames, dtype=torch.bool, device=device)
    target = torch.zeros(1, frames, STATE_DIM, device=device)
    batch = {'frame_mask': mask, 'loss_frame_mask': mask.clone(),
        'state_target': target, 'state_weight': torch.zeros_like(target),
        'note_mask': mask.clone(), 'note_rest': torch.zeros_like(mask),
        'note_phase': torch.linspace(0., 1., frames, device=device)[None],
        'note_duration': torch.ones_like(mask, dtype=torch.float32)}
    output = {'state': torch.zeros_like(target, requires_grad=True)}
    return config, batch, output


def support_pitch(batch):
    """共同轨迹的两个分量必须各有真实质量，F0/颤音是否监督由测试另行选择。"""
    for name in ('base_cents', 'transition_cents'):
        batch['state_weight'][..., STATE_INDEX[name]] = 1.


class StateCouplingDifferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_all_eleven_named_axes_and_only_those_axes_receive_gradients(self):
        self.assertEqual(len(COUPLING_AXES), 11)
        p = torch.zeros(1, 2, STATE_DIM, requires_grad=True)
        y = torch.zeros_like(p)
        y[:, 1] = .5
        loss = state_coupling_difference_loss(p, y, torch.ones_like(p))
        self.assertEqual(loss.item(), .125)
        loss.backward()
        expected = [[0, time, axis] for time in range(2) for axis in sorted(COUPLING_AXES)]
        self.assertEqual(torch.nonzero(p.grad).tolist(), expected)
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_each_axis_uses_minimum_neighbor_quality_and_one_common_denominator(self):
        p = torch.zeros(1, 3, STATE_DIM, requires_grad=True)
        y, w = torch.zeros_like(p), torch.zeros_like(p)
        cq, rms = STATE_INDEX['egg_contact_quotient'], STATE_INDEX['dyn_log_rms']
        y[0, :, cq] = torch.tensor([0., 1., 1.5])
        y[0, :, rms] = torch.tensor([0., .5, -.5])
        w[0, :, cq] = torch.tensor([1., .25, .5])
        w[0, :, rms] = torch.tensor([.8, .4, .1])
        # 四个真实帧对误差 .5/.125/.125/.5，双端 min 质量 .25/.4/.25/.1。
        loss = state_coupling_difference_loss(p, y, w)
        self.assertAlmostEqual(loss.item(), .25625, places=7)
        loss.backward()
        self.assertNotEqual(p.grad[0, 0, cq].item(), 0.)
        self.assertNotEqual(p.grad[0, 2, rms].item(), 0.)

    def test_constant_offsets_do_not_impose_a_coupling_slope_or_style(self):
        p = torch.zeros(1, 4, STATE_DIM, requires_grad=True)
        # 各轴斜率可相反；只要求逐轴跟随本条 GT，不硬编码推响度后的方向。
        with torch.no_grad():
            for i, axis in enumerate(COUPLING_AXES):
                p[0, :, axis] = torch.arange(4) * (.125 if i % 2 else -.125)
        y = p.detach() + .25
        loss = state_coupling_difference_loss(p, y, torch.ones_like(p))
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertTrue(torch.equal(p.grad, torch.zeros_like(p)))

    def test_context_unknown_gaps_and_padding_cannot_create_pairs(self):
        config, batch, output = objective_fixture(7)
        batch['loss_frame_mask'][:, :2] = False
        batch['frame_mask'][:, -1] = False
        batch['state_weight'][..., COUPLING_AXES] = 1.
        batch['state_weight'][:, 4] = 0.
        batch['state_target'][:, 3, COUPLING_AXES] = .5
        hidden = ~batch['loss_frame_mask'] | ~batch['frame_mask']
        batch['state_target'][hidden] = float('nan')
        batch['state_weight'][hidden] = float('nan')
        batch['state_target'][:, 4] = float('nan')
        with torch.no_grad():
            output['state'][hidden] = float('nan')
            output['state'][:, 4] = float('nan')
        terms = supervised_objectives(output, batch, config)
        terms['state_coupling_diff'].backward()
        self.assertEqual(terms['state_coupling_diff'].item(), .125)
        gradient = output['state'].grad
        self.assertTrue(torch.isfinite(gradient).all())
        for frame in (0, 1, 4, 5, 6):
            self.assertEqual(gradient[:, frame].abs().sum().item(), 0.)
        self.assertGreater(gradient[:, 2:4].abs().sum().item(), 0.)

    def test_unknown_single_frames_and_separate_samples_return_connected_zero(self):
        for frames in (0, 1, 4):
            with self.subTest(frames=frames):
                p = torch.full((2, frames, STATE_DIM), float('nan'), requires_grad=True)
                y, w = torch.full_like(p, float('nan')), torch.zeros_like(p)
                if frames:
                    # 即使两条样本分别有孤立观测，也不能跨 batch 末首拼出差分。
                    p = p.detach().clone()
                    p[0, -1], y[0, -1], w[0, -1] = 0., 0., 1.
                    p[1, 0], y[1, 0], w[1, 0] = .5, .5, 1.
                    p.requires_grad_()
                loss = state_coupling_difference_loss(p, y, w)
                loss.backward()
                self.assertEqual(loss.item(), 0.)
                self.assertTrue(torch.equal(p.grad, torch.zeros_like(p)))

    def test_invalid_supported_values_and_quality_fail_loudly(self):
        axis = COUPLING_AXES[0]
        for name, bad, error_type in (('target', float('nan'), ValueError),
                ('prediction', float('inf'), FloatingPointError),
                ('weight', -.1, ValueError), ('weight', float('nan'), ValueError)):
            with self.subTest(name=name, bad=bad):
                values = {key: torch.zeros(1, 2, STATE_DIM) for key in ('prediction', 'target')}
                values['weight'] = torch.ones_like(values['prediction'])
                values[name][0, 0, axis] = bad
                with self.assertRaises(error_type):
                    state_coupling_difference_loss(**values)

    def test_terms_are_unscaled_and_total_applies_config_weight_once(self):
        config, batch, output = objective_fixture(3)
        batch['state_weight'][..., COUPLING_AXES] = 1.
        batch['state_target'][:, 1, COUPLING_AXES] = .5
        first = supervised_objectives(output, batch, config)
        changed = deepcopy(config)
        changed.loss.state_coupling_diff = .35
        second = supervised_objectives(output, batch, changed)
        self.assertEqual(first['state_coupling_diff'].item(), .125)
        self.assertEqual(first['state_coupling_diff'].item(), second['state_coupling_diff'].item())
        self.assertAlmostEqual((second['total'] - first['total']).item(), .3 * .125, places=7)
        self.assertNotIn('glide', first)


class GlideEdgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def pitch_case(self, frames=101):
        config, batch, output = objective_fixture(frames)
        support_pitch(batch)
        batch['state_target'][..., STATE_INDEX['base_cents']] = .25
        return config, batch, output

    def test_exact_150ms_onset_and_offset_have_1p5_weight_middle_has_1(self):
        for phase, factor in ((0., 1.5), (.149, 1.5), (.15, 1.5),
                (.151, 1.), (.5, 1.), (.849, 1.), (.85, 1.5), (.851, 1.5), (1., 1.5)):
            with self.subTest(phase=phase):
                config, batch, output = self.pitch_case(1)
                batch['note_phase'].fill_(phase)
                terms = supervised_objectives(output, batch, config)
                self.assertAlmostEqual(terms['pitch'].item(), .5 * .25 ** 2 * factor, places=7)
                terms['pitch'].backward()
                self.assertAlmostEqual(output['state'].grad[0, 0, STATE_INDEX['base_cents']].item(),
                                       -.25 * factor, places=6)

    def test_edge_multiplier_does_not_disappear_in_weighted_denominator(self):
        config, batch, output = self.pitch_case()
        normal = deepcopy(config)
        normal.loss.glide_edge_weight = 1.
        unweighted = supervised_objectives(output, batch, normal)['pitch']
        weighted = supervised_objectives(output, batch, config)['pitch']
        # 0..15 与 85..100 共 32 帧；中段 69 帧仍是 1x。
        self.assertAlmostEqual((weighted / unweighted).item(), 1. + .5 * 32 / 101, places=6)
        # 只剩边缘有效时也应放大 1.5 倍，不能随权重归一化变回 1x。
        batch['state_weight'][:, 1:] = 0.
        a = supervised_objectives(output, batch, normal)['pitch']
        b = supervised_objectives(output, batch, config)['pitch']
        self.assertAlmostEqual((b / a).item(), 1.5, places=6)

    def test_quality_minimum_is_preserved_under_local_edge_scale(self):
        config, batch, output = self.pitch_case(2)
        batch['note_phase'][0] = torch.tensor([.1, .5])
        batch['state_weight'][0, :, STATE_INDEX['base_cents']] = torch.tensor([.25, .8])
        batch['state_weight'][0, :, STATE_INDEX['transition_cents']] = torch.tensor([.9, .5])
        loss = supervised_objectives(output, batch, config)['pitch']
        self.assertAlmostEqual(loss.item(), (.25 * 1.5 + .5) / .75 * .03125, places=7)

    def test_sum_respects_different_contract_scales_and_opposite_parts_cancel(self):
        config, batch, output = objective_fixture(1)
        support_pitch(batch)
        batch['note_phase'].fill_(.5)
        base, transition = STATE_INDEX['base_cents'], STATE_INDEX['transition_cents']
        with torch.no_grad():
            output['state'][..., base], output['state'][..., transition] = .25, .125
        loss = supervised_objectives(output, batch, config)['pitch']
        self.assertAlmostEqual(loss.item(), .125, places=7)
        loss.backward()
        self.assertEqual(output['state'].grad[0, 0, transition].item(),
                         2. * output['state'].grad[0, 0, base].item())
        with torch.no_grad():
            output['state'][..., transition] = -.125
        # +300c base 与 -300c transition 的共同轨迹严格为零，不强拉任一分解。
        output['state'].grad = None
        loss = supervised_objectives(output, batch, config)['pitch']
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertTrue(torch.equal(output['state'].grad, torch.zeros_like(output['state'])))

    def test_f0_and_vibrato_supervision_do_not_receive_the_edge_multiplier(self):
        for name in ('f0', 'vibrato_cents'):
            with self.subTest(name=name):
                config, batch, output = objective_fixture(1)
                axis = STATE_INDEX[name]
                batch['state_weight'][..., axis] = 1.
                batch['state_target'][..., axis] = .5
                self.assertEqual(supervised_objectives(output, batch, config)['pitch'].item(), .125)

    def test_straight_tone_does_not_create_vibrato_gradients(self):
        config, batch, output = self.pitch_case()
        supervised_objectives(output, batch, config)['pitch'].backward()
        for name in ('vibrato_cents', 'vibrato_rate_hz', 'vibrato_extent_cents'):
            self.assertEqual(output['state'].grad[..., STATE_INDEX[name]].abs().sum().item(), 0.)

    def test_same_midi_repeated_notes_use_real_phase_not_id_changes(self):
        config, batch, output = self.pitch_case(6)
        batch['note_midi'] = torch.full((1, 6), 69.)
        batch['note_id'] = torch.ones(1, 6, dtype=torch.int64)
        batch['note_phase'][0] = torch.tensor([.1, .5, .9, .1, .5, .9])
        loss = supervised_objectives(output, batch, config)['pitch']
        self.assertAlmostEqual(loss.item(), .03125 * (4 * 1.5 + 2) / 6, places=7)
        batch['note_id'][0] = torch.arange(6)
        self.assertEqual(supervised_objectives(output, batch, config)['pitch'].item(), loss.item())

    def test_cropped_long_note_uses_source_seconds_not_crop_endpoints(self):
        config, batch, output = self.pitch_case(5)
        batch['note_duration'].fill_(10.)
        batch['note_phase'][0] = torch.tensor([.2, .3, .4, .5, .6])
        self.assertEqual(supervised_objectives(output, batch, config)['pitch'].item(), .03125)
        # 同一相位不等于同一真实时间：长音 .1 相位对应 1s，不能套用 10% 比例窗。
        batch['note_phase'].fill_(.1)
        self.assertEqual(supervised_objectives(output, batch, config)['pitch'].item(), .03125)

    def test_rest_unknown_note_and_missing_score_cannot_invent_glide_edges(self):
        config, batch, output = self.pitch_case(1)
        for name in ('note_rest', 'note_mask'):
            sample = deepcopy(batch)
            sample[name].fill_(name == 'note_rest')
            sample['note_phase'].fill_(float('nan'))
            self.assertEqual(supervised_objectives(output, sample, config)['pitch'].item(), .03125)
        for name in ('note_phase', 'note_duration', 'note_rest'):
            batch.pop(name)
        self.assertEqual(supervised_objectives(output, batch, config)['pitch'].item(), .03125)
        batch['note_phase'] = torch.zeros(1, 1)
        with self.assertRaisesRegex(ValueError, '完整'):
            supervised_objectives(output, batch, config)

    def test_nan_prefix_padding_and_unknown_component_have_exact_zero_gradient(self):
        config, batch, output = self.pitch_case(6)
        batch['loss_frame_mask'][:, :2] = False
        batch['frame_mask'][:, -1] = False
        hidden = ~batch['loss_frame_mask'] | ~batch['frame_mask']
        batch['state_target'][hidden] = float('nan')
        batch['state_weight'][hidden] = float('nan')
        batch['note_phase'][hidden] = float('nan')
        batch['note_duration'][hidden] = float('inf')
        # 当前句一帧缺失 transition，不能从 base 标签捏造共同轨迹。
        batch['state_weight'][:, 3, STATE_INDEX['transition_cents']] = 0.
        batch['state_target'][:, 3, STATE_INDEX['transition_cents']] = float('nan')
        with torch.no_grad():
            output['state'][hidden] = float('nan')
            output['state'][:, 3, STATE_INDEX['transition_cents']] = float('nan')
        terms = supervised_objectives(output, batch, config)
        terms['total'].backward()
        self.assertTrue(torch.isfinite(terms['total']))
        gradient = output['state'].grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertEqual(gradient[hidden].abs().sum().item(), 0.)
        self.assertEqual(gradient[:, 3].abs().sum().item(), 0.)
        self.assertGreater(gradient[:, 2:5].abs().sum().item(), 0.)

    def test_invalid_supported_note_metadata_is_rejected(self):
        for name, value in (('note_phase', float('nan')), ('note_phase', 1.1),
                            ('note_duration', float('inf')), ('note_duration', 0.)):
            with self.subTest(name=name, value=value):
                config, batch, output = self.pitch_case(1)
                batch[name].fill_(value)
                with self.assertRaisesRegex(ValueError, '有效有声音符'):
                    supervised_objectives(output, batch, config)

    def test_acoustic_task_does_not_enable_var_coupling_or_pitch(self):
        config, batch, output = objective_fixture(3)
        config.task = 'acoustic'
        batch['mel'] = torch.zeros(1, 3, 128)
        output['mel'] = torch.zeros_like(batch['mel'], requires_grad=True)
        terms = supervised_objectives(output, batch, config)
        self.assertEqual(set(terms), {'total', 'mel'})


class HPhysicalIntegrationTests(unittest.TestCase):
    def test_audio_gap_excludes_coupling_pairs_and_glide_even_with_positive_quality(self):
        # 复现五帧中间音频缺口：谱面/监督时轴仍有效且质量未预先清零。
        for name, axis_name in (('state_coupling_diff', 'egg_contact_quotient'),
                                ('pitch', 'base_cents')):
            with self.subTest(name=name):
                config, batch, output = objective_fixture(5)
                batch['audio_frame_mask'] = torch.tensor([[True, True, False, True, True]])
                axis = STATE_INDEX[axis_name]
                batch['state_weight'][..., axis] = 1.
                if name == 'pitch':
                    support_pitch(batch)
                    batch['note_phase'].fill_(.1)
                batch['state_target'][:, 2, axis] = .5
                loss = supervised_objectives(output, batch, config)[name]
                loss.backward()
                self.assertEqual(loss.item(), 0.)
                self.assertTrue(torch.equal(output['state'].grad, torch.zeros_like(output['state'])))

    def test_audio_mask_sanitizes_all_audio_derived_targets_weights_and_logits(self):
        config, batch, output = objective_fixture(9)
        batch['audio_frame_mask'] = torch.tensor([[False, False, True, True, False, True, True, True, False]])
        batch['state_weight'].fill_(1.)
        batch['state_target'][:, 3] = .25
        batch['state_target'][:, 6] = -.25
        batch['oral_polarity'] = torch.zeros(1, 9, 4, dtype=torch.int64)
        batch['oral_polarity_weight'] = torch.ones(1, 9, 4)
        batch['oral_polarity_mask'] = torch.ones(1, 9, 4, dtype=torch.bool)
        output['oral_polarity_logits'] = torch.zeros(1, 9, 4, 3, requires_grad=True)
        output['voiced_logits'] = torch.zeros(1, 9, requires_grad=True)
        reference_output = {key: value.detach().clone().requires_grad_() for key, value in output.items()}
        reference_batch = deepcopy(batch)
        # 用显式交集作为独立参考，而非按被测实现重算有效性。
        reference_batch['loss_frame_mask'] &= reference_batch['audio_frame_mask']
        expected = supervised_objectives(reference_output, reference_batch, config)
        expected['total'].backward()
        hidden = ~batch['audio_frame_mask']
        for name in ('state_target', 'state_weight', 'oral_polarity_weight'):
            batch[name][hidden] = float('nan')
        batch['oral_polarity'] = batch['oral_polarity'].float()
        batch['oral_polarity'][hidden] = float('nan')
        batch['note_phase'][hidden] = float('nan')
        batch['note_duration'][hidden] = float('inf')
        with torch.no_grad():
            for value in output.values():
                value[hidden] = float('nan')
        actual = supervised_objectives(output, batch, config)
        actual['total'].backward()
        for name in actual:
            torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0, msg=name)
        for name, value in output.items():
            torch.testing.assert_close(value.grad, reference_output[name].grad, rtol=0, atol=0, msg=name)
            self.assertTrue(torch.isfinite(value.grad).all(), name)
            self.assertEqual(value.grad[hidden].count_nonzero().item(), 0, name)
            self.assertGreater(value.grad[~hidden].abs().sum().item(), 0., name)

    def test_duration_keeps_independent_token_masks_when_all_audio_is_unavailable(self):
        config, batch, output = objective_fixture(5)
        batch['audio_frame_mask'] = torch.zeros_like(batch['frame_mask'])
        batch['state_weight'].fill_(float('nan'))
        batch['state_target'].fill_(float('nan'))
        with torch.no_grad():
            output['state'].fill_(float('nan'))
        batch['tokens'] = torch.tensor([[1, 2, 3, 0]])
        batch['token_mask'] = torch.tensor([[True, True, False, False]])
        batch['loss_token_mask'] = torch.tensor([[False, True, True, True]])
        batch['token_durations'] = torch.tensor([[float('nan'), 3., float('nan'), float('nan')]])
        output['log_duration'] = torch.zeros(1, 4, requires_grad=True)
        terms = supervised_objectives(output, batch, config)
        terms['total'].backward()
        self.assertGreater(terms['duration'].item(), 0.)
        for name, value in terms.items():
            if name not in ('total', 'duration'):
                self.assertEqual(value.item(), 0., name)
        self.assertEqual(torch.nonzero(output['log_duration'].grad).tolist(), [[0, 1]])
        self.assertTrue(torch.equal(output['state'].grad, torch.zeros_like(output['state'])))

    def test_audio_frame_mask_rejects_shape_dtype_type_and_device_mismatch(self):
        bad_masks = [torch.ones(1, 1, dtype=torch.bool), torch.ones(5, dtype=torch.bool),
                     torch.ones(2, 5, dtype=torch.bool), torch.ones(1, 5),
                     torch.ones(1, 5, dtype=torch.int64), [[True] * 5], None]
        if torch.cuda.is_available():
            bad_masks.append(torch.ones(1, 5, dtype=torch.bool, device='cuda'))
        for task in ('variance', 'acoustic'):
            for audio in bad_masks:
                with self.subTest(task=task, audio=str(audio)):
                    config, batch, output = objective_fixture(5)
                    config.task = task
                    batch['audio_frame_mask'] = audio
                    if task == 'acoustic':
                        batch['mel'] = torch.zeros(1, 5, 128)
                        output['mel'] = torch.zeros_like(batch['mel'], requires_grad=True)
                    with self.assertRaisesRegex(ValueError, 'audio_frame_mask'):
                        supervised_objectives(output, batch, config)

    def test_audio_gap_also_excludes_acoustic_macro_weight_nan(self):
        config, batch, output = objective_fixture(5)
        config.task = 'acoustic'
        batch['audio_frame_mask'] = torch.tensor([[True, True, False, True, True]])
        batch['mel'] = torch.zeros(1, 5, 128)
        output['mel'] = torch.ones_like(batch['mel'], requires_grad=True)
        batch['macro_env'] = torch.zeros(1, 5, 12)
        batch['macro_weight'] = torch.ones_like(batch['macro_env'])
        batch['macro_mask'] = torch.ones_like(batch['macro_env'], dtype=torch.bool)
        output['macro_env'] = torch.ones_like(batch['macro_env'], requires_grad=True)
        for name in ('mel', 'macro_env', 'macro_weight'):
            batch[name][:, 2] = float('nan')
        with torch.no_grad():
            output['mel'][:, 2] = float('nan')
            output['macro_env'][:, 2] = float('nan')
        terms = supervised_objectives(output, batch, config)
        terms['total'].backward()
        self.assertEqual(terms['mel'].item(), .5)
        self.assertEqual(terms['macro_envelope'].item(), .5)
        self.assertEqual(terms['macro_difference'].item(), 0.)
        for name in ('mel', 'macro_env'):
            self.assertTrue(torch.isfinite(output[name].grad).all())
            self.assertEqual(output[name].grad[:, 2].count_nonzero().item(), 0)
            self.assertGreater(output[name].grad[:, :2].abs().sum().item(), 0.)

    def test_real_var_graph_backward_without_optimizer_or_file_writes(self):
        """实际小 VAR 前向/VJP，仅验证接线，不作训练收敛与听感验收。"""
        from modules.neural.split import VarianceSinger
        from test.test_v3_model import fixture_batch, fixture_config, fixture_state
        torch.set_num_threads(2)
        torch.manual_seed(20261210)
        config = fixture_config()
        config.loss = Config().loss
        config.task = 'variance'
        model = VarianceSinger(config, 8, 2, 1)
        batch = fixture_batch(frames=32)
        batch['loss_frame_mask'] = batch['frame_mask'].clone()
        batch['loss_frame_mask'][:, :5] = False
        batch['state_target'] = fixture_state(batch)
        batch['state_weight'] = torch.ones_like(batch['state_target'])
        batch['oral_polarity'] = torch.zeros(2, 32, 4, dtype=torch.int64)
        batch['oral_polarity_weight'] = torch.zeros(2, 32, 4)
        batch['token_durations'] = torch.tensor([[11, 11, 10], [11, 11, 10]])
        output = model(batch)
        output['state'].retain_grad()
        terms = supervised_objectives(output, batch, config)
        self.assertTrue(torch.isfinite(torch.stack(list(terms.values()))).all())
        (terms['pitch'] + terms['state_coupling_diff']).backward()
        self.assertEqual(output['state'].grad[:, :5].abs().sum().item(), 0.)
        gradient = model.prior.pitch.weight.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0.)

    @unittest.skipUnless(torch.cuda.is_available(), '当前真实环境无 CUDA')
    def test_cuda_bf16_outputs_and_vjp_match_fp32_reference(self):
        config, batch, output = objective_fixture(25, device='cuda')
        support_pitch(batch)
        batch['state_weight'][..., COUPLING_AXES] = 1.
        batch['state_target'][..., STATE_INDEX['base_cents']] = .25
        batch['state_target'][:, 12:, COUPLING_AXES] = .5
        output['state'] = output['state'].detach().to(torch.bfloat16).requires_grad_()
        fp32 = {'state': output['state'].detach().float().requires_grad_()}
        reference = supervised_objectives(fp32, batch, config)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            actual = supervised_objectives(output, batch, config)
        for name in ('pitch', 'state_coupling_diff', 'total'):
            torch.testing.assert_close(actual[name], reference[name], rtol=1.e-6, atol=1.e-7)
        actual['total'].backward()
        reference['total'].backward()
        torch.testing.assert_close(output['state'].grad.float(), fp32['state'].grad,
                                   rtol=.01, atol=1.e-5)
        self.assertTrue(torch.isfinite(output['state'].grad).all())

    def test_state_cache_and_onnx_contract_sources_match_h_section_baseline(self):
        """只读逐 SHA 检查边界源码；不能冒充已经重新导出或重跑全部缓存。"""
        path = Path('artifacts/h_section_20261210/baseline.json')
        if not path.is_file():
            self.skipTest('当前检出未附带 H 节本地基线回执')
        baseline = json.loads(path.read_text(encoding='utf-8'))
        # 基线的文件映射由生产封存工具生成，不依赖测试自行定义的新契约。
        hashes = next(value for value in baseline.values()
                      if isinstance(value, dict) and 'basics/contract.py' in value)
        for name in ('basics/contract.py', 'preprocessing/v3_contract.py',
                     'preprocessing/v3_cache.py', 'deployment/contracts.py',
                     'modules/neural/model.py', 'modules/neural/split.py'):
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256(Path(name).read_bytes()).hexdigest(), hashes[name])
        self.assertEqual(STATE_DIM, 32)
        self.assertEqual(ONNX_INTERFACE, 'chaosinger.v3.onnx.v1')
        self.assertEqual(len(contract_hash()), 64)


if __name__ == '__main__':
    unittest.main()
