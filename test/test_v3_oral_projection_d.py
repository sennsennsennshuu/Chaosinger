"""SPEC D 专项：相对唇口投影、真实 ACO 增益图及无歧义前端别名。

所有小模型/可控描述子只用于机制与反例门禁，不能冒充真实器官标定或
正式 384d 学习效果。测试不下载模型、不访问云端、不启动正式训练。
"""
from __future__ import annotations

from copy import deepcopy
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from basics.config import Config, LossConfig, TrainingConfig, config_from_dict, load_config
from basics.contract import STATE_DIM, STATE_INDEX, STATE_SLICES, decode_state
from inference.native_score import (MOUTH_OPENING_ALIAS_CONTRACT, encode_score_overrides,
                                    plan_score)
from modules.neural.oral_gain import (DB_TO_LOG_AMPLITUDE, controlled_gain_intervention)
from modules.neural.split import AcousticSinger, VarianceSinger
from preprocessing.oral_projection import project_oral_actions
from preprocessing.v3_features import extract_features, waveform_features
from test.test_v3_model import fixture_batch, fixture_config, fixture_state
from test.test_v3_preprocessing import fixture
from training.physical_objective import oral_gain_decoupling_loss, supervised_objectives


def lip_fixture():
    """同一句共享相对参考内反复 a/u/m，三者下颌位完全相同。"""
    data = fixture(seconds=2.4)
    n = len(data['observations'])
    labels = np.arange(n) // 20 % 3
    gap = np.asarray([1., .22, .025])[labels]
    front_air = np.asarray([1., .15, .02])[labels]
    protrusion = np.asarray([0., .9, .2])[labels]
    obs = data['observations']
    obs[:, 111], obs[:, 114], obs[:, 117] = gap / 2., -gap / 2., -.6
    obs[:, 13], obs[:, 15] = front_air, .6
    obs[:, 110], obs[:, 113] = protrusion, protrusion
    return data, labels


def project(data):
    """严格复用生产投影和真实交付观测合同，不另写标签计算。"""
    return project_oral_actions(data['observations'], data['quality_scores'],
        data['valid_frames'], pitch=data['pitch'], frame_period_s=.01)


class OralProjectionDTests(unittest.TestCase):
    def test_u_m_have_lower_relative_radiation_with_identical_jaw(self):
        data, labels = lip_fixture()
        out = project(data)
        aperture = out['oral_projection'][:, 0]
        # 比较共享参考窗内的运动投影，不拿不同歌手的恒定零点比绝对口径。
        interior = (np.arange(len(labels)) > 25) & (np.arange(len(labels)) < 210)
        a, u, m = [aperture[(labels == index) & interior].mean() for index in range(3)]
        self.assertGreater(a - u, .5)
        self.assertGreater(a - m, .6)
        np.testing.assert_array_equal(data['observations'][:, 117], np.float32(-.6))
        self.assertTrue(out['oral_mask'][:, 0].all())

    def test_lip_gap_overrides_conflicting_jaw_motion(self):
        data = fixture()
        t = np.arange(len(data['observations'])) * .01
        obs = data['observations']
        obs[:, 111], obs[:, 114] = t, -t
        obs[:, 117] = 4. * t  # 下切牙上抬，与净唇距增大相反。
        obs[:, 13], obs[:, 15] = 1., 1.
        out = project(data)
        self.assertTrue((out['oral_polarity'][15:-15, 0] == 1).all())

    def test_protrusion_requires_real_front_air_narrowing_to_deduct(self):
        data, _ = lip_fixture()
        corrected = project(data)['oral_projection'][:, 0]
        no_ema = deepcopy(data)
        no_ema['observations'][:, [110, 113]] = 0.
        base = project(no_ema)['oral_projection'][:, 0]
        self.assertGreater(float((base - corrected).max()), .05)
        self.assertGreaterEqual(float((base - corrected).min()), -1.e-6)
        # tMRI profile[1] 不是气道，不得因为改它而制造收窄。
        wrong_slot = deepcopy(data)
        wrong_slot['observations'][:, 14] = np.arange(len(corrected)) * 100.
        np.testing.assert_array_equal(project(wrong_slot)['oral_projection'], project(data)['oral_projection'])
        broad = deepcopy(data)
        broad['observations'][:, 13] = 1.
        broad_no_ema = deepcopy(broad)
        broad_no_ema['observations'][:, [110, 113]] = 0.
        np.testing.assert_array_equal(project(broad)['oral_projection'], project(broad_no_ema)['oral_projection'])

    def test_missing_protrusion_does_not_invent_closure_or_disable_valid_lips(self):
        data, _ = lip_fixture()
        data['quality_scores'][:, [110, 113]] = 0.
        out = project(data)
        no_ema = deepcopy(data)
        no_ema['observations'][:, [110, 113]] = np.nan
        np.testing.assert_array_equal(out['oral_projection'], project(no_ema)['oral_projection'])
        self.assertTrue(out['oral_mask'][:, 0].all())

    def test_positive_scale_and_offsets_preserve_closure_and_polarity(self):
        data, _ = lip_fixture()
        original = project(data)
        data['observations'][:, 13:] = 2.5 * data['observations'][:, 13:] + 11.
        changed = project(data)
        np.testing.assert_allclose(original['oral_projection'][:, :3], changed['oral_projection'][:, :3], atol=3.e-5)
        np.testing.assert_array_equal(original['oral_polarity'][:, :3], changed['oral_polarity'][:, :3])

    def test_unvoiced_invalid_and_silence_are_unknown_geometry(self):
        data, _ = lip_fixture()
        data['pitch']['voicing_probability'][20:50] = .05
        data['pitch']['voicing_logit'][20:50] = -3.
        data['pitch']['valid_frames'][70:100] = False
        data['quality_scores'][120:150] = 0.
        signal = np.ones(len(data['observations']), bool)
        signal[170:200] = False
        out = project_oral_actions(data['observations'], data['quality_scores'], data['valid_frames'],
            pitch=data['pitch'], frame_period_s=.01, signal_mask=signal)
        for first, last in ((20, 50), (70, 100), (120, 150), (170, 200)):
            self.assertFalse(out['oral_mask'][first:last, :3].any())
            self.assertFalse(out['oral_polarity_mask'][first:last, :3].any())
            self.assertFalse(out['oral_weight'][first:last, :3].any())
        self.assertFalse(out['oral_polarity_mask'][50:56, :3].any())

    def test_valid_constant_is_deadzone_not_masked_or_anatomical_closed(self):
        data, _ = lip_fixture()
        data['observations'][:, 13:] = 2.
        out = project(data)
        self.assertTrue(out['oral_mask'][:, :3].all())
        self.assertTrue(out['oral_polarity_mask'][6:, :3].all())
        self.assertTrue((out['oral_polarity'][6:, :3] == 0).all())
        self.assertTrue((out['oral_projection'][:, :3] == 0).all())

    def test_high_energy_closed_and_low_energy_open_are_separate_features(self):
        data, labels = lip_fixture()
        # 强闭口/弱开口是反例数据；几何描述子保持由独立模态给出。
        t = np.arange(len(data['waveform'])) / data['sample_rate']
        frame_labels = np.minimum((t / .01).astype(int), len(labels) - 1)
        loudness = np.where(labels[frame_labels] == 0, .035, .25)
        # 咽腔轴使用真实 VR HF 证据。显式加入远高于 -120dBFS 地板的带内谐波，
        # 避免用纯 220Hz 的数值泄漏测试高频增益不变性；几何两轴仍要求逐值相等。
        data['waveform'] = (loudness * (np.sin(2. * np.pi * 220. * t)
            + .05 * np.sin(2. * np.pi * 7000. * t))).astype(np.float32)
        out = extract_features(**data)
        n = len(out['dynamics'])
        audio_labels = labels[np.minimum((np.arange(n) * 512 / 44100 / .01).astype(int), len(labels)-1)]
        a, u = audio_labels == 0, audio_labels == 1
        self.assertLess(out['dynamics'][a, 0].mean(), out['dynamics'][u, 0].mean() - .3)
        self.assertGreater(out['oral_projection'][a, 0].mean(), out['oral_projection'][u, 0].mean() + .4)
        raised = deepcopy(data)
        raised['waveform'] = data['waveform'] * 1.25
        again = extract_features(**raised)
        np.testing.assert_array_equal(again['oral_projection'][:, :2], out['oral_projection'][:, :2])
        # 高频 dB 以 float32 存储，局部归一化可放大最后几个量化位；限制在 1e-4。
        np.testing.assert_allclose(again['oral_projection'][:, 2], out['oral_projection'][:, 2], rtol=0, atol=1e-4)
        np.testing.assert_allclose(again['observations'][:, 5] - out['observations'][:, 5],
            20 * np.log10(1.25), rtol=0, atol=5e-6)


class MouthOpeningAliasDTests(unittest.TestCase):
    def encode(self, source, **other):
        return encode_score_overrides({'mouth_opening': source, **other}, 3, .1, torch.device('cpu'))

    def test_signed_default_never_guesses_unit_from_positive_value(self):
        out = self.encode(.4)
        value = decode_state(out['state'])
        torch.testing.assert_close(value['jaw_lip_aperture'], torch.full((1, 3), .4))
        self.assertEqual(out['state_mask'].sum().item(), 3.)
        self.assertTrue((out['state_mask'][..., STATE_INDEX['dyn_log_rms']] == 0).all())
        self.assertEqual(MOUTH_OPENING_ALIAS_CONTRACT['default_range'], 'signed')

    def test_explicit_unit_scalar_list_and_curve(self):
        for source, expected in (({'range': 'unit', 'value': .4}, [-.2] * 3),
                ({'range': 'unit', 'value': [0., .5, 1.]}, [-1., 0., 1.]),
                ({'range': 'unit', 'times': [0., .2], 'values': [0., 1.]}, [-1., 0., 1.])):
            with self.subTest(source=source):
                value = decode_state(self.encode(source)['state'])['jaw_lip_aperture']
                torch.testing.assert_close(value, torch.tensor([expected]))

    def test_signed_curve_and_input_immutable(self):
        requested = {'mouth_opening': {'times': [0., .2], 'values': [-1., 1.]}, 'dyn_log_rms': -3.}
        before = deepcopy(requested)
        out = encode_score_overrides(requested, 3, .1, 'cpu')
        self.assertEqual(requested, before)
        torch.testing.assert_close(decode_state(out['state'])['jaw_lip_aperture'], torch.tensor([[-1., 0., 1.]]))
        self.assertEqual(out['state'].shape[-1], STATE_DIM)

    def test_invalid_range_conflicts_and_invisible_invalid_knots_rejected(self):
        sources = [True, 1.1, float('nan'), {'range': 'guess', 'value': .4},
            {'range': 'unit', 'value': -.1}, {'range': 'unit', 'values': [0., 1.1], 'times': [0., 10.]},
            {'value': .4, 'unexpected': 2.}, [0., True, 1.], {'times': [0., 0.], 'values': [0., 1.]}]
        for source in sources:
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.encode(source)
        with self.assertRaisesRegex(ValueError, '只能'):
            self.encode(.4, jaw_lip_aperture=.2)

    def test_public_export_config_declares_the_same_alias_and_rejects_tampering(self):
        import yaml
        from pathlib import Path
        import tempfile
        from deployment.speakers import phoneme_metadata
        from deployment.voicebank_config import write_voicebank_config, verify_voicebank_config
        manifest = {key: None for key in ('schema_version', 'interface', 'task', 'model',
            'inputs', 'outputs', 'audio', 'state_contract_sha256', 'source_filter_revision')}
        manifest.update(schema_version=3, task='acoustic', tables_sha256='f' * 64,
            interface='chaosinger.v3.onnx.v1', model='model.onnx', inputs=['tokens'], outputs=['mel'],
            audio={'sample_rate': 44100, 'hop_size': 512, 'n_fft': 2048, 'win_size': 2048,
                   'num_mels': 128, 'fmin': 40, 'fmax': 16000},
            speaker_mode='runtime_id', frozen_speaker_id=None,
            speaker_embeddings={'files': {'s': 's.emb'}, 'dtype': 'float32_little_endian', 'dimension': 32},
            vocabulary={'<pad>': 0, 'AP': 1, 'SP': 2, 'zh:a': 3},
            speakers={'s': 0}, languages={'zh': 0})
        manifest.update(phoneme_metadata(manifest['vocabulary']))
        root = Path('artifacts/v3_oral_projection_d')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='test_alias_config_', dir=root) as directory:
            directory = Path(directory)
            write_voicebank_config(directory, manifest)
            self.assertTrue(verify_voicebank_config(directory, manifest))
            config = yaml.safe_load((directory / 'config.yaml').read_text(encoding='utf-8'))
            alias = config['state_aliases']['mouth_opening']
            self.assertEqual(alias, MOUTH_OPENING_ALIAS_CONTRACT)
            alias['default_range'] = 'unit'
            (directory / 'config.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '公开配置'):
                verify_voicebank_config(directory, manifest)

    def test_full_score_plan_receives_alias_without_changing_other_axes(self):
        class DurationModel:
            def predict_durations(self, tokens, *args, **kwargs):
                return torch.ones_like(tokens, dtype=torch.float32)
        score = {'schema_version': 3, 'speaker': 's', 'language': 'zh',
            'notes': [{'midi': 60, 'duration': .2, 'phonemes': ['a']}],
            'state': {'mouth_opening': {'range': 'unit', 'value': .1}}}
        plan = plan_score(score, DurationModel(), Config(), {'<pad>': 0, 'zh:a': 1, 'AP': 2, 'SP': 3}, {'s': 0}, {'zh': 0})
        self.assertTrue((plan.overrides['state_mask'][..., 28] == 1).all())
        self.assertTrue((plan.overrides['state_mask'][..., 29:] == 0).all())
        torch.testing.assert_close(decode_state(plan.overrides['state'])['jaw_lip_aperture'],
            torch.full_like(plan.batch['note_midi'], -.8))


class GainDecouplingDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(1208)
        self.config = fixture_config()
        self.config.task = 'acoustic'
        self.config.loss = LossConfig()
        self.config.training = TrainingConfig(oral_gain_probability=1., oral_gain_max_db=3.)
        self.batch = fixture_batch(frames=16)
        self.state = fixture_state(self.batch)
        self.state[..., 28] = torch.tensor([-.65, .65])[:, None]
        self.batch.update(state=self.state, state_target=self.state.clone(), state_weight=torch.ones_like(self.state),
            f0=torch.full((2, 16), 440.), voiced=torch.ones(2, 16, dtype=torch.bool),
            mel=torch.full((2, 16, 16), -5.), macro_env=torch.zeros(2, 16, 12),
            macro_weight=torch.ones(2, 16, 12))

    def test_real_waveform_gain_matches_log_rms_intervention(self):
        waveform = (.1 * np.sin(np.arange(8192) * .04)).astype(np.float32)
        gain_db = 2.5
        a = waveform_features(waveform, 44100)
        b = waveform_features(waveform * math.exp(gain_db * DB_TO_LOG_AMPLITUDE), 44100)
        np.testing.assert_allclose(b['dynamics'][:, 0] - a['dynamics'][:, 0], gain_db * DB_TO_LOG_AMPLITUDE, atol=5.e-7)
        np.testing.assert_allclose(b['dynamics'][:, 1], a['dynamics'][:, 1], atol=2.e-5)

    def test_gain_changes_level_channels_preserves_exact_oral_axes_and_quality(self):
        before = self.state.clone()
        quality = self.batch['state_weight'].clone()
        out = controlled_gain_intervention(self.state, self.batch, self.batch['voiced'], max_db=3., gain_db=[3., -3.])
        torch.testing.assert_close(out['state'][..., 28:], before[..., 28:], atol=0, rtol=0)
        torch.testing.assert_close(self.state, before, atol=0, rtol=0)
        torch.testing.assert_close(self.batch['state_weight'], quality, atol=0, rtol=0)
        original, altered = decode_state(before), decode_state(out['state'])
        torch.testing.assert_close(altered['dyn_log_rms'] - original['dyn_log_rms'],
            torch.tensor([3., -3.])[:, None].expand(2, 16) * DB_TO_LOG_AMPLITUDE)
        torch.testing.assert_close(altered['hf_harmonic_db_0'] - original['hf_harmonic_db_0'],
            torch.tensor([3., -3.])[:, None].expand(2, 16))
        torch.testing.assert_close(altered['dyn_sf_ring'], original['dyn_sf_ring'], atol=0, rtol=0)
        self.assertTrue((out['state'].abs() <= 1).all())

    def test_unvoiced_unknown_audio_padding_cannot_become_gain_supervision(self):
        self.batch['voiced'][:, 2] = False
        self.batch['state_weight'][:, 3, 28] = 0.
        self.batch['state_weight'][:, 4, 25] = 0.
        self.batch['audio_frame_mask'] = self.batch['frame_mask'].clone()
        self.batch['audio_frame_mask'][:, 5] = False
        self.batch['frame_mask'][:, 6] = False
        out = controlled_gain_intervention(self.state, self.batch, self.batch['voiced'], max_db=3., gain_db=[1., -1.])
        self.assertEqual(out['weight'][:, 2:7].sum().item(), 0.)
        torch.testing.assert_close(out['state'][..., 28:], self.state[..., 28:], atol=0, rtol=0)
        torch.testing.assert_close(out['state'][:, 5:7], self.state[:, 5:7], atol=0, rtol=0)

    def test_rms_headroom_prevents_saturation_instead_of_clipping_oral_labels(self):
        self.state[:, :, 25] = .999
        out = controlled_gain_intervention(self.state, self.batch, self.batch['voiced'], max_db=3., gain_db=[3., 3.])
        self.assertTrue((out['gain_db'].abs() < .1).all())
        self.assertTrue((out['state'].abs() <= 1).all())
        torch.testing.assert_close(out['state'][..., 28:], self.state[..., 28:], atol=0, rtol=0)

    def test_directional_headroom_keeps_valid_gain_away_from_saturation(self):
        self.state[0, :, 10] = -1.
        self.state[1, :, 10] = 1.
        out = controlled_gain_intervention(self.state, self.batch, self.batch['voiced'], max_db=3., gain_db=[2., -2.])
        torch.testing.assert_close(out['gain_db'], torch.tensor([2., -2.]))
        self.assertTrue((out['weight'] > 0).all())
        self.assertTrue((out['state'].abs() <= 1).all())

    def test_collapsed_loudness_mouth_interaction_has_finite_nonzero_gradient(self):
        mouth = self.state[..., 28, None]
        texture = torch.linspace(-1., 1., 16)
        reference = -5. + mouth * texture
        self.batch['mel'] = reference.detach()
        shift = torch.tensor([.2, -.2])[:, None, None]
        coupling = torch.tensor(1., requires_grad=True)
        wrong = reference + shift + coupling * shift * mouth * texture
        output = {'mel': reference, 'oral_gain': {'mel': wrong, 'log_gain': shift,
            'weight': torch.ones(2, 16)}}
        loss = oral_gain_decoupling_loss(output, self.batch)
        loss.backward()
        self.assertGreater(loss.item(), .0001)
        self.assertTrue(torch.isfinite(coupling.grad))
        self.assertGreater(coupling.grad.abs().item(), .0001)
        output['oral_gain']['mel'] = reference + shift
        self.assertLess(oral_gain_decoupling_loss(output, self.batch).item(), 1.e-10)

    def test_original_dynamic_timbre_relation_is_not_decorrelated(self):
        # 两原样本间允许任意力度-谱形相关，只约束每个样本的局部录音增益。
        texture = torch.linspace(-.8, .8, 16)
        original = self.state[..., 25, None] * texture + self.state[..., 28, None] * texture.square() - 5.
        shift = torch.tensor([.3, -.3])[:, None, None]
        self.batch['mel'] = original.detach()
        output = {'mel': original, 'oral_gain': {'mel': original + shift, 'log_gain': shift,
            'weight': torch.ones(2, 16)}}
        self.assertLess(oral_gain_decoupling_loss(output, self.batch).item(), 1.e-10)

    def test_real_acoustic_training_branch_backpropagates_into_mel_and_film(self):
        model = AcousticSinger(self.config, 5, 2, 1).train()
        out = model(self.batch)
        self.assertIn('oral_gain', out)
        torch.testing.assert_close(out['oral_gain']['state'][..., 28:], self.state[..., 28:], atol=0, rtol=0)
        terms = supervised_objectives(out, self.batch, self.config)
        self.assertIn('oral_gain_decoupling', terms)
        loss = terms['oral_gain_decoupling']
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.)
        loss.backward()
        gradients = {name: parameter.grad for name, parameter in model.named_parameters() if parameter.grad is not None}
        self.assertTrue(all(torch.isfinite(value).all() for value in gradients.values()))
        self.assertGreater(gradients['mel.weight'].abs().sum().item(), 0.)
        film = [value.abs().sum().item() for name, value in gradients.items() if 'modulation' in name]
        self.assertTrue(film and max(film) > 0.)
        # 只有 total 使用配置权重，统计项保持原尺度。
        others = sum(getattr(self.config.loss, key) * value for key, value in terms.items()
                     if key not in ('total', 'oral_gain_decoupling'))
        torch.testing.assert_close(terms['total'], others + self.config.loss.oral_gain_decoupling * loss)

    def test_dropout_rng_replay_is_exact_for_zero_gain_control(self):
        self.config.model.dropout = self.config.model.drop_path_rate = .1
        model = AcousticSinger(self.config, 5, 2, 1).train()
        def zero_gain(state, batch, voiced, *, max_db):
            return {'state': state, 'log_gain': state.new_zeros(2, 1, 1),
                    'gain_db': state.new_zeros(2), 'weight': state.new_ones(2, 16)}
        with patch('modules.neural.oral_gain.controlled_gain_intervention', side_effect=zero_gain):
            out = model(self.batch)
        torch.testing.assert_close(out['oral_gain']['mel'], out['mel'], atol=0, rtol=0)
        out['oral_gain']['mel'].sum().backward()
        self.assertTrue(torch.isfinite(model.mel.weight.grad).all())

    def test_batch_48_gain_checkpoint_preserves_rng_and_gradients(self):
        """B=48 覆盖 FP32/BF16 SDPA 和增益非重入重算，反向前后 RNG 必须相同。"""
        from torch.nn import functional as functional

        self.config.model.dropout = self.config.model.drop_path_rate = .1
        batch = {name: value.repeat(24, *([1] * (value.ndim - 1)))
            for name, value in self.batch.items()}
        attention = functional.scaled_dot_product_attention
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model = AcousticSinger(self.config, 5, 2, 1).train()
                with patch('torch.nn.functional.scaled_dot_product_attention', wraps=attention) as sdpa:
                    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
                        out = model(batch)
                        loss = oral_gain_decoupling_loss(out, batch)
                    self.assertIn('oral_gain', out)
                    self.assertEqual(tuple(out['oral_gain']['state'].shape), (48, 16, 32))
                    self.assertEqual(tuple(out['oral_gain']['weight'].shape), (48, 16))
                    self.assertTrue((out['oral_gain']['weight'] > 0).any())
                    rng = torch.get_rng_state().clone()
                    self.assertGreater(loss.item(), 0.)
                    loss.backward()
                    # 同时核验 checkpoint 重算后的 Q/K/V 仍使用调用时的 autocast 精度。
                    self.assertGreater(sdpa.call_count, 0)
                    self.assertTrue(all(call.args[0].dtype == dtype for call in sdpa.call_args_list))
                    self.assertTrue(all(call.args[0].shape[0] == 48 for call in sdpa.call_args_list))
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                gradient = model.mel.weight.grad
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient.abs().sum().item(), 0.)
                film_gradients = [parameter.grad for name, parameter in model.named_parameters()
                    if 'modulation' in name and parameter.grad is not None]
                self.assertTrue(film_gradients)
                self.assertTrue(all(torch.isfinite(gradient).all() for gradient in film_gradients))
                self.assertGreater(sum(gradient.abs().sum().item() for gradient in film_gradients), 0.)

    def test_eval_has_no_random_gain_no_rng_consumption_and_exact_original_output(self):
        model = AcousticSinger(self.config, 5, 2, 1).eval()
        before = torch.get_rng_state().clone()
        out = model(self.batch)
        after = torch.get_rng_state().clone()
        self.assertNotIn('oral_gain', out)
        self.assertTrue(torch.equal(before, after))
        reference = model.render_external(self.batch, self.batch['f0'], self.batch['voiced'], self.state)
        torch.testing.assert_close(out['mel'], reference['mel'], atol=0, rtol=0)
        again = model(self.batch)
        torch.testing.assert_close(out['mel'], again['mel'], atol=0, rtol=0)

    def test_disabled_or_no_grad_never_adds_random_training_branch(self):
        model = AcousticSinger(self.config, 5, 2, 1).train()
        for mode in ('disabled', 'no_grad'):
            with self.subTest(mode=mode):
                if mode == 'disabled':
                    self.config.training.oral_gain_probability = 0.
                    out = model(self.batch)
                else:
                    self.config.training.oral_gain_probability = 1.
                    with torch.no_grad():
                        out = model(self.batch)
                self.assertNotIn('oral_gain', out)

    def test_all_unknown_and_mel_floor_are_excluded_from_auxiliary_gradients(self):
        for floor in (False, True):
            prediction = torch.full((2, 16, 16), -5., requires_grad=True)
            if floor:
                self.batch['mel'][:] = math.log(1.e-5)
            weight = torch.ones(2, 16) if floor else torch.zeros(2, 16)
            output = {'mel': prediction.detach(), 'oral_gain': {'mel': prediction,
                'log_gain': torch.ones(2, 1, 1) * .2, 'weight': weight}}
            loss = oral_gain_decoupling_loss(output, self.batch)
            loss.backward()
            self.assertEqual(loss.item(), 0.)
            self.assertTrue(torch.equal(prediction.grad, torch.zeros_like(prediction)))

    def test_formal_config_and_parameter_counts_remain_independent_384_ffn4(self):
        config = load_config('configs/acoustic.yaml')
        self.assertEqual((config.model.hidden_size, config.model.ffn_multiplier), (384, 4))
        self.assertEqual(config.loss.oral_gain_decoupling, .05)
        self.assertEqual(config.training.oral_gain_probability, .25)
        with torch.device('meta'):
            variance = VarianceSinger(config, 500, 20, 3)
            acoustic = AcousticSinger(config, 500, 20, 3)
        self.assertEqual(sum(p.numel() for p in variance.parameters()), 124830029)
        self.assertEqual(sum(p.numel() for p in acoustic.parameters()), 129226648)

    def test_invalid_gain_config_is_rejected(self):
        for key, value in (('oral_gain_probability', 1.1), ('oral_gain_probability', -.1),
                ('oral_gain_max_db', 0.), ('oral_gain_max_db', 7.), ('oral_gain_max_db', float('nan'))):
            config = Config().to_dict()
            config['training'][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                config_from_dict(config)


if __name__ == '__main__':
    unittest.main()
