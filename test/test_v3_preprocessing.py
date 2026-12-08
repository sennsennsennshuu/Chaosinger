"""v3 预处理的数值、未知标签门控及缓存事务门禁。

测试夹具只使用内部小数组，不定义正式模型档位。临时音频和缓存全部位于
v3/artifacts；不改 v2、不训练、也不访问云端。真实 ONNX 门禁另在同前缀文件。
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from basics.phonemes import phoneme_metadata
from basics.contract import STATE_FIELDS, STATE_INDEX
from preprocessing.v3_contract import (PROJECT_ROOT, V3Analyzer, load_observation_contract,
    ObservationContract, input_path, ANALYZER_OUTPUTS, PITCH_OUTPUTS, canonical_json)
from preprocessing.oral_projection import project_oral_actions, OralProjectionConfig
from preprocessing.v3_features import (extract_features, waveform_features, f0_trajectory_labels,
    align_observations)
from preprocessing.v3_cache import V3FeatureCache, FrozenFeatureReader, load_manifest, load_item, validate_feature_arrays, audit_supervision


TABLES = {'vocabulary': {'<pad>': 0, 'test_language:a': 1, 'test_language:b': 2, 'AP': 3, 'SP': 4},
          'speakers': {'test_singer': 0}, 'languages': {'test_language': 0}}
TABLES.update(phoneme_metadata(TABLES['vocabulary']))

def refresh_test_binding_digests(document):
    """篡改夹具同时重封全部摘要，确保测试命中当前源码／模型验签而非早期摘要损坏。

    仅用于负例测试，不能用于正式缓存迁移或规避 producer 验签。
    """
    from preprocessing.cache_incremental import binding_fingerprints
    document['binding_sha256'] = hashlib.sha256(canonical_json(document['binding']).encode('utf-8')).hexdigest()
    document['core_producer_sha256'], document['feature_producer_sha256'] = binding_fingerprints(
        document['binding'], document['tables'])


class TestVRSeparator:
    """显式 CPU 单元替身；两轨严格重构输入，不把它当作真实 VR 声学验收。

    默认按固定比例划分，用来测试接口、网格和门控。需要谐波／噪声对照的
    专项用例须自行提供已知两轨，真实区分能力另由真实模型门禁验证。
    """

    def __init__(self, harmonic_gain=.8):
        self.harmonic_gain = harmonic_gain

    def separate(self, waveform, sample_rate):
        wave = np.asarray(waveform, dtype=np.float32)
        harmonic = np.ascontiguousarray(wave * self.harmonic_gain)
        return harmonic, np.ascontiguousarray(wave - harmonic)


def fixture(seconds=2.4, frequency=220.):
    """真实单位的可控数组夹具；故意给空观测头有限值检验不可转成真值。"""
    sr, hop = 44100, 512
    wave_t = np.arange(round(sr * seconds)) / sr
    wave = (.12 * np.sin(2 * np.pi * frequency * wave_t)).astype(np.float32)
    t = np.arange(int(np.floor(seconds * 100)) + 1) * .01
    n = len(t)
    obs = np.zeros((n, 119), np.float32)
    obs[:, 0], obs[:, 1], obs[:, 2] = np.log2(frequency), .95, .5
    obs[:, 3:5] = 12345.  # 模拟异常占位输出，仍必须被永久屏蔽。
    obs[:, 5:9], obs[:, 9:13] = -35., -50.
    obs[:, 13], obs[:, 15] = t, t
    obs[:, 16], obs[:, 17] = t, t
    obs[:, 23], obs[:, 24] = t, t
    obs[:, [101, 102, 104, 105, 107, 108, 111]] = t[:, None]
    obs[:, 114], obs[:, 117] = -t, -t
    obs[:, 37:101:2] = np.linspace(-1, 1, 32)
    obs[:, 38:101:2] = np.linspace(0, 1, 32)[None] + t[:, None] * np.linspace(-.2, .2, 32)
    pitch = {'f0_hz': np.full(n, frequency, np.float32),
        'log2_f0_hz': np.full(n, np.log2(frequency), np.float32),
        'voicing_probability': np.full(n, .95, np.float32),
        'voicing_logit': np.full(n, np.log(19.), np.float32),
        'local_probability_mass': np.full(n, .9, np.float32), 'valid_frames': np.ones(n, bool)}
    frames = len(wave) // hop
    clock = np.arange(frames) * hop / sr
    mapping = np.where(clock < seconds / 2, 1, 2).astype(np.int64)
    align = {'tokens': np.array([1, 2], np.int64), 'mel2ph': mapping,
        'token_durations': np.bincount(mapping, minlength=3)[1:].astype(np.int64),
        'speaker_id': np.array(0, np.int64), 'language_id': np.array(0, np.int64),
        'frame_mask': np.ones(frames, bool), 'note_midi': np.full(frames, 57., np.float32),
        'note_rest': np.zeros(frames, bool), 'note_duration': np.full(frames, seconds, np.float32),
        'note_phase': (clock / seconds).astype(np.float32),
        'phone_phase': ((clock % (seconds / 2)) / (seconds / 2)).astype(np.float32)}
    return {'waveform': wave, 'sample_rate': sr, 'vr_separator': TestVRSeparator(), 'observations': obs,
        'quality_scores': np.full_like(obs, .9), 'valid_frames': np.ones(n, bool),
        'pitch': pitch, 'rmvpe': {'f0_hz': np.full(n, frequency, np.float32),
            'voiced': np.ones(n, bool), 'valid_frames': np.ones(n, bool), 'frame_times_s': t}, 'alignment': align, 'mel': np.zeros((frames, 128), np.float32)}


def fixture_arrays(**changes):
    values = fixture()
    values.update(changes)
    return extract_features(**values)


class TestV3PreprocessingContract(unittest.TestCase):
    def test_real_metadata_has_119_and_117(self):
        c = load_observation_contract()
        self.assertEqual(c.available.shape, (119,))
        self.assertEqual(int(c.available.sum()), 117)
        self.assertEqual(np.flatnonzero(~c.available).tolist(), [3, 4])
        self.assertEqual(c.audit()['sensor_provenance']['ema']['slots'], ['TT', 'TB', 'TD', 'UL', 'LL', 'LI'])

    def test_no_training_counts_cannot_be_declared_available(self):
        doc = copy.deepcopy(load_observation_contract().metadata)
        doc['observations']['available'][3] = True
        with self.assertRaisesRegex(ValueError, '119'):
            ObservationContract.from_metadata(doc)

    def test_reordered_ema_names_are_rejected(self):
        doc = copy.deepcopy(load_observation_contract().metadata)
        doc['observations']['names'][101:103] = reversed(doc['observations']['names'][101:103])
        with self.assertRaises(ValueError):
            ObservationContract.from_metadata(doc)

    def test_finite_untrained_outputs_stay_nan_and_false(self):
        arrays = fixture_arrays()
        self.assertTrue(np.isnan(arrays['observations'][:, 3:5]).all())
        self.assertFalse(arrays['observation_mask'][:, 3:5].any())
        self.assertTrue((arrays['observation_quality'][:, 3:5] == 0).all())
        self.assertTrue(np.isfinite(arrays['physical_targets']).all())

    def test_observation_empty_vibrato_heads_have_no_effect(self):
        first = fixture()
        second = copy.deepcopy(first)
        second['observations'][:, 3:5] = [-999., 999.]
        a, b = extract_features(**first), extract_features(**second)
        for key in ('vibrato_rate_hz', 'vibrato_extent_cents', 'physical_targets'):
            np.testing.assert_array_equal(a[key], b[key])

    def test_quality_zero_is_unknown_even_at_zero_threshold(self):
        f = fixture()
        f['quality_scores'][:] = 0
        a = extract_features(**f, oral_config=OralProjectionConfig(min_quality=0))
        # analyzer 全零质量只撤销其独有观察；VR HF8 来自显式独立分离器。
        self.assertFalse(a['observation_mask'][:, :5].any())
        self.assertFalse(a['observation_mask'][:, 13:].any())
        self.assertTrue(a['observation_mask'][:, 5:13].all())
        self.assertTrue((a['observation_quality'][:, 5:13] == 1).all())
        self.assertFalse(a['oral_mask'].any())

    def test_relative_paths_are_required(self):
        for value in ('H:/Chaosinger/v2/data', 'C:\\temp\\thing'):
            with self.assertRaises(ValueError):
                input_path(value)

    def test_source_nyquist_survives_upsampling(self):
        a = fixture_arrays(source_sample_rate=16000)
        self.assertTrue(a['observation_mask'][:, 5].any())
        self.assertFalse(a['observation_mask'][:, 6:9].any())
        self.assertFalse(a['observation_mask'][:, 10:13].any())
        self.assertFalse(a['physical_weights'][:, [STATE_INDEX[f'hf_harmonic_db_{i}'] for i in (1, 2, 3)]].any())


class TestV3PreprocessingOral(unittest.TestCase):
    def _oral(self, f, **kwargs):
        return project_oral_actions(f['observations'], f['quality_scores'], f['valid_frames'],
            pitch=f['pitch'], frame_period_s=.01, **kwargs)

    def test_jaw_opening_has_positive_direction_not_curvature(self):
        a = self._oral(fixture())
        self.assertTrue((a['oral_polarity'][15:-15, 0] == 1).all())
        self.assertTrue((a['oral_projection'].max(axis=0) <= 1).all())
        self.assertTrue((a['oral_projection'].min(axis=0) >= -1).all())

    def test_closing_reverses_jaw_polarity(self):
        f = fixture()
        f['observations'][:, 13:] *= -1
        a = self._oral(f)
        self.assertTrue((a['oral_polarity'][15:-15, 0] == -1).all())

    def test_geometry_offset_and_positive_scale_do_not_change_projection(self):
        f = fixture()
        a = self._oral(f)
        f['observations'][:, 13:] = 3 * f['observations'][:, 13:] + 12
        b = self._oral(f)
        np.testing.assert_allclose(a['oral_projection'][:, :3], b['oral_projection'][:, :3], atol=2e-5)
        np.testing.assert_array_equal(a['oral_polarity'][:, :3], b['oral_polarity'][:, :3])

    def test_low_quality_is_masked_instead_of_neutral_truth(self):
        f = fixture()
        f['quality_scores'][60:90] = .01
        a = self._oral(f)
        self.assertFalse(a['oral_mask'][60:90].any())
        self.assertFalse(a['oral_polarity_mask'][60:90].any())
        self.assertFalse(a['oral_polarity_mask'][90:96, :3].any())

    def test_invalid_pitch_masks_all_axes(self):
        f = fixture()
        f['pitch']['valid_frames'][50:100] = False
        a = self._oral(f)
        self.assertFalse(a['oral_mask'][50:100].any())

    def test_consonant_has_negative_air_polarity_without_smoothing_into_vowel(self):
        f = fixture()
        f['pitch']['voicing_probability'][:80] = .05
        f['pitch']['voicing_logit'][:80] = -np.log(19.)
        f['observations'][:80, 5:9], f['observations'][:80, 9:13] = -65, -35
        a = self._oral(f)
        self.assertTrue((a['oral_polarity'][1:80, 3] == -1).all())
        self.assertFalse(a['oral_mask'][:80, :3].any())
        self.assertEqual(a['oral_polarity'][80, 3], 1)

    def test_constant_valid_geometry_is_deadzone_zero(self):
        f = fixture()
        f['observations'][:, 13:] = 1
        a = self._oral(f)
        self.assertTrue((a['oral_polarity'][10:, :3] == 0).all())
        self.assertTrue(a['oral_polarity_mask'][10:, :3].any())


class TestV3PreprocessingWaveAndPitch(unittest.TestCase):
    def test_macro_subframe_major_positive_negative_magnitudes(self):
        blocks = np.repeat(np.array([1., -2., 3., -4.]), 128)
        a = waveform_features(blocks.astype(np.float32), 44100)
        np.testing.assert_allclose(a['macro_env'][0], [1,0,1, 0,2,2, 3,0,3, 0,4,4])
        self.assertTrue(a['macro_mask'].all())

    def test_macro_rms_uses_recording_not_squared_peak(self):
        block = np.tile(np.array([1., 0.]), 256).astype(np.float32)
        a = waveform_features(block, 44100)
        np.testing.assert_allclose(a['macro_env'][0, 2::3], np.sqrt(.5))

    def test_dynamic_rms_is_natural_log(self):
        sr = 44100
        t = np.arange(sr * 2) / sr
        wave = .1 * np.sin(2 * np.pi * 220 * t)
        wave[sr:] *= 2
        a = waveform_features(wave.astype(np.float32), sr)
        self.assertAlmostEqual(float(np.median(a['dynamics'][110:160, 0]) - np.median(a['dynamics'][25:70, 0])), np.log(2), delta=.015)
        self.assertTrue(np.isfinite(a['dynamics']).all())

    def test_pitch_decomposition_reconstructs_measured_f0(self):
        f = fixture()
        t = np.arange(len(f['rmvpe']['f0_hz'])) * .01
        f['rmvpe']['f0_hz'] *= np.exp2((20 + 50 * t + 25 * np.sin(2 * np.pi * 5.5 * t)) / 1200).astype(np.float32)
        a = extract_features(**f)
        cents = a['base_cents'] + a['transition_cents'] + a['vibrato_cents']
        reconstructed = 440 * np.exp2((a['note_midi'] - 69) / 12 + cents / 1200)
        good = a['pitch_decomposition_mask']
        np.testing.assert_allclose(reconstructed[good], a['f0'][good], atol=8e-4)

    def test_vibrato_rate_and_blooming_extent_are_measured(self):
        t = np.arange(400) * .01
        amplitude = 5 + 55 * np.clip((t - .3) / 3, 0, 1)
        f0 = 220 * np.exp2(amplitude * np.sin(2 * np.pi * 5.5 * t) / 1200)
        a = f0_trajectory_labels(f0, np.ones(len(t), bool), frame_period_s=.01,
            note_midi=np.full(len(t), 57.))
        stable = a['vibrato_rate_mask'] & (t > .5) & (t < 3.5)
        self.assertGreater(int(stable.sum()), 200)
        self.assertAlmostEqual(float(np.median(a['vibrato_rate_hz'][stable])), 5.5, delta=.3)
        self.assertGreater(float(a['vibrato_extent_cents'][260:320].mean()), float(a['vibrato_extent_cents'][60:100].mean()) * 2)

    def test_straight_tone_has_no_fabricated_vibrato_rate(self):
        a = f0_trajectory_labels(np.full(200, 220.), np.ones(200, bool), frame_period_s=.01)
        self.assertFalse(a['vibrato_rate_mask'].any())
        self.assertFalse(a['pitch_decomposition_mask'].any())

    def test_f0_gap_has_no_interpolated_truth(self):
        f = fixture()
        f['rmvpe']['valid_frames'][60:80] = False
        a = extract_features(**f)
        selected = (a['frame_times_s'] >= .60) & (a['frame_times_s'] <= .79)
        self.assertFalse(a['f0_mask'][selected].any())
        self.assertTrue((a['f0'][selected] == 0).all())

    def test_two_endpoint_support_no_extrapolation(self):
        values = np.array([1., 2., 3.])
        out, _, good = align_observations(values, np.ones(3), np.array([True, False, True]),
            np.array([0., .01, .02]), np.array([0., .005, .01, .015, .02, .025]))
        np.testing.assert_array_equal(good[:, 0], [True, False, False, False, True, False])
        np.testing.assert_array_equal(out[:, 0], [1,0,0,0,3,0])

    def test_onset_is_strictly_less_than_150ms(self):
        a = fixture_arrays(note_onsets_s=[.2])
        times = a['frame_times_s']
        expected = (times >= .2) & (times < .35)
        np.testing.assert_array_equal(a['onset_window_mask'], expected)
        self.assertFalse(a['onset_mask'][~expected].any())
        self.assertTrue(a['onset_features_mask'][expected].any())

    def test_trimmed_sustain_does_not_become_new_onset(self):
        f = fixture()
        clock = np.arange(len(f['alignment']['note_phase'])) * 512 / 44100
        f['alignment']['note_phase'] = ((clock + 1) / 4).astype(np.float32)
        f['alignment']['note_duration'][:] = 4
        a = extract_features(**f)
        self.assertFalse(a['onset_window_mask'].any())

    def test_silence_has_energy_target_but_no_observer_truth(self):
        f = fixture()
        f['waveform'][:] = 0
        f['rmvpe']['f0_hz'][:] = 0
        f['rmvpe']['voiced'][:] = False
        a = extract_features(**f)
        self.assertFalse(a['observation_mask'].any())
        self.assertFalse(a['oral_mask'].any())
        self.assertFalse(a['f0_mask'].any())
        self.assertTrue(a['dynamics_mask'][:, 0].all())

    def test_low_sample_rate_cannot_invent_ring_band(self):
        a = waveform_features(np.ones(8000, np.float32), 8000)
        self.assertFalse(a['dynamics_mask'][:, 2].any())

    def test_unknown_alignment_and_legacy_state_are_rejected(self):
        f = fixture()
        f['alignment']['condition_state'] = np.zeros((len(f['alignment']['mel2ph']), 19), np.float32)
        with self.assertRaisesRegex(ValueError, '旧状态'):
            extract_features(**f)


class TestV3PreprocessingCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays = fixture_arrays()
        cls.parent = PROJECT_ROOT / 'artifacts' / 'test_v3_preprocessing'
        cls.parent.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='case_', dir=self.parent)
        self.addCleanup(self.temp.cleanup)
        self.relative = Path(self.temp.name).relative_to(PROJECT_ROOT).as_posix()
        self.cache = V3FeatureCache(self.relative, dataset_stage='pretrain', binding={'test_only': 'numerical_fixture'}, tables=TABLES)
        self.input_sha = hashlib.sha256(b'original_audio_and_alignment').hexdigest()

    def test_roundtrip_manifest_schema_sha_and_unknown_masks(self):
        entry = self.cache.put('zh:歌手/样本', self.arrays, input_sha256=self.input_sha)
        self.cache.mark_complete(['zh:歌手/样本'])
        path = self.relative + '/manifest.json'
        doc = load_manifest(path, fixture_binding=self.cache.binding)
        self.assertTrue(doc['complete'])
        self.assertEqual(doc['state_contract']['state_dim'], 32)
        self.assertEqual(doc['feature_contract']['supervised_observation_dimensions'], 117)
        actual = load_item(path, 'zh:歌手/样本', fixture_binding=self.cache.binding)
        np.testing.assert_array_equal(actual['physical_targets'], self.arrays['physical_targets'])
        self.assertTrue(np.isnan(actual['observations'][:, 3:5]).all())
        self.assertEqual(doc['dataset_stage'], 'pretrain')
        self.assertEqual(set(entry['payloads']), {'features', 'analysis'})
        for role, part in entry['payloads'].items():
            payload = (self.cache.root / part['file']).read_bytes()[part['offset']:part['offset'] + part['size_bytes']]
            self.assertEqual(hashlib.sha256(payload).hexdigest(), part['sha256'])

    def test_new_input_sha_cannot_reuse_old_uid(self):
        self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        self.assertIsNone(self.cache.get('a', input_sha256='f' * 64))
        self.assertIsNotNone(self.cache.get('a', input_sha256=self.input_sha))

    def test_corrupted_payload_is_rejected(self):
        entry = self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        path = self.cache.root / entry['payloads']['features']['file']
        payload = bytearray(path.read_bytes())
        payload[len(payload) // 2] ^= 1
        path.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            self.cache.get('a')

    def test_source_binding_change_rejects_resume(self):
        with self.assertRaisesRegex(ValueError, '绑定变化'):
            V3FeatureCache(self.relative, dataset_stage='pretrain', binding={'test_only': 'different_generator'}, tables=TABLES)

    def test_cache_output_cannot_escape_to_v2(self):
        with self.assertRaises(ValueError):
            V3FeatureCache('../v2/artifacts/forbidden_preprocessing_test', dataset_stage='pretrain', binding={}, tables=TABLES)

    def test_old_schema_manifest_is_rejected(self):
        document = json.loads(self.cache.path.read_bytes())
        document['schema_version'] = 2
        self.cache.path.write_text(json.dumps(document), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '非 v3'):
            load_manifest(self.relative + '/manifest.json', fixture_binding=self.cache.binding)

    def test_legacy_state_width_rejected_before_any_payload_write(self):
        bad = dict(self.arrays)
        bad['physical_targets'] = np.zeros((len(bad['frame_mask']), 19), np.float32)
        with self.assertRaisesRegex(ValueError, '19'):
            self.cache.put('bad', bad, input_sha256=self.input_sha)
        self.assertTrue(all(p.stat().st_size == 0 for p in self.cache.data_paths.values()))

    def test_missing_token_mapping_is_rejected(self):
        bad = dict(self.arrays)
        bad['token_durations'] = bad['token_durations'] + 1
        with self.assertRaisesRegex(ValueError, '帧映射'):
            validate_feature_arrays(bad)

    def test_interrupted_manifest_commit_keeps_prior_item_readable(self):
        self.cache.put('first', self.arrays, input_sha256=self.input_sha)
        with mock.patch.object(self.cache, '_store_entry', side_effect=OSError('test_injected_transaction_failure')):
            with self.assertRaisesRegex(OSError, 'injected'):
                self.cache.put('second', self.arrays, input_sha256=self.input_sha)
        self.assertIsNotNone(self.cache.get('first'))
        self.assertIsNone(self.cache.get('second'))
        self.cache.put('second', self.arrays, input_sha256=self.input_sha)
        self.cache.mark_complete(['first', 'second'])

    def test_superseded_blocks_retire_only_after_verified_commit(self):
        first = self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        changed = dict(self.arrays)
        changed['mel'] = self.arrays['mel'] + .1
        second = self.cache.put('a', changed, input_sha256='a' * 64)
        self.assertNotEqual(first['sha256'], second['sha256'])
        self.assertEqual(first['payloads']['analysis'], second['payloads']['analysis'])
        self.assertNotEqual(first['payloads']['features']['offset'], second['payloads']['features']['offset'])
        np.testing.assert_allclose(self.cache.get('a')['mel'], changed['mel'])
        self.assertTrue(json.loads(self.cache.path.read_bytes())['cleanup'])

    def test_tables_are_explicit_and_not_inferred_from_current_tokens(self):
        self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        self.cache.mark_complete(['a'])
        doc = load_manifest(self.relative + '/manifest.json', fixture_binding=self.cache.binding)
        self.assertEqual(doc['tables'], TABLES)
        self.assertTrue((self.cache.root / 'tables.json').is_file())
        bad = dict(self.arrays)
        bad['language_id'] = np.array(1, np.int64)
        with self.assertRaisesRegex(ValueError, '完整 ID 表'):
            self.cache.put('bad', bad, input_sha256=self.input_sha)

    def test_frozen_reader_never_reparses_manifest_in_hot_path(self):
        self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        self.cache.mark_complete(['a'])
        reader = FrozenFeatureReader(self.relative + '/manifest.json', fixture_binding=self.cache.binding)
        from preprocessing import v3_cache
        with mock.patch.object(v3_cache, '_read_manifest_file', side_effect=AssertionError('O(N) manifest parse')):
            for _ in range(3):
                np.testing.assert_array_equal(reader['a']['mel2ph'], self.arrays['mel2ph'])
                self.assertTrue(reader.load_entry(reader.entries[0])['frame_mask'].any())

    def test_frozen_reader_rejects_manifest_replacement(self):
        self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        self.cache.mark_complete(['a'])
        reader = FrozenFeatureReader(self.relative + '/manifest.json', fixture_binding=self.cache.binding)
        with self.cache.path.open('ab') as handle:
            handle.write(b' ')
        with self.assertRaisesRegex(ValueError, '已变化'):
            reader[0]

    def test_frozen_reader_rejects_table_change(self):
        self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        self.cache.mark_complete(['a'])
        reader = FrozenFeatureReader(self.relative + '/manifest.json', fixture_binding=self.cache.binding)
        with (self.cache.root / 'tables.json').open('ab') as handle:
            handle.write(b' ')
        with self.assertRaisesRegex(ValueError, '已变化'):
            reader[0]

    def test_frozen_reader_rejects_incomplete_dataset(self):
        self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        with self.assertRaisesRegex(ValueError, '完整封口'):
            FrozenFeatureReader(self.relative + '/manifest.json', fixture_binding=self.cache.binding)

    def test_uncommitted_data_tails_recovered_after_recording_reason(self):
        self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        committed = {role: path.stat().st_size for role, path in self.cache.data_paths.items()}
        with mock.patch.object(self.cache, '_store_entry', side_effect=OSError('test_crash')):
            with self.assertRaises(OSError):
                self.cache.put('uncommitted', self.arrays, input_sha256=self.input_sha)
        self.assertTrue(all(path.stat().st_size > committed[role] for role, path in self.cache.data_paths.items()))
        recovered = V3FeatureCache(self.relative, dataset_stage='pretrain', binding={'test_only': 'numerical_fixture'}, tables=TABLES)
        self.assertEqual({role: path.stat().st_size for role, path in recovered.data_paths.items()}, committed)
        self.assertTrue(recovered._current()['cleanup'])
        self.assertIsNotNone(recovered.get('a'))


    def _formal_cache(self):
        formal = V3FeatureCache(self.relative + '/formal', dataset_stage='pretrain', tables=TABLES)
        formal.put('a', self.arrays, input_sha256=self.input_sha, sample_metadata={
            'dataset_name': 'numerical_fixture', 'label_mode': 'full_label', 'quality_tier': 'standard', 'stages': ['pretrain']})
        formal.mark_complete(['a'])
        return formal

    def test_formal_reader_rejects_self_consistent_old_source_binding(self):
        formal = self._formal_cache()
        path = self.relative + '/formal/manifest.json'
        document = load_manifest(path)
        document['binding']['producer']['preprocessing/oral_projection.py'] = '0' * 64
        refresh_test_binding_digests(document)
        formal.path.write_text(canonical_json(document), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '当前 producer'):
            load_manifest(path)

    def test_formal_reader_rejects_changed_model_or_metadata_binding(self):
        formal = self._formal_cache()
        path = self.relative + '/formal/manifest.json'
        original = formal.path.read_bytes()
        for role in ('analyzer', 'pitch'):
            for field in ('graph_sha256', 'metadata_sha256'):
                with self.subTest(role=role, field=field):
                    document = json.loads(original)
                    document['binding']['models'][role][field] = '0' * 64
                    refresh_test_binding_digests(document)
                    formal.path.write_text(canonical_json(document), encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, '当前 producer'):
                        FrozenFeatureReader(path)
        formal.path.write_bytes(original)

    def test_frozen_reader_detects_generator_change_on_hot_path(self):
        self._formal_cache()
        reader = FrozenFeatureReader(self.relative + '/formal/manifest.json', require_core_support=False)
        from preprocessing import v3_cache
        real_identity = v3_cache._file_identity
        def identity(path):
            result = real_identity(path)
            return (*result[:-1], result[-1] + 1) if Path(path).name == 'oral_projection.py' else result
        with mock.patch.object(v3_cache, '_file_identity', side_effect=identity):
            with self.assertRaisesRegex(ValueError, '生成源码'):
                reader['a']

    def test_reader_identity_changes_when_input_binding_changes(self):
        self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        self.cache.mark_complete(['a'])
        path = self.relative + '/manifest.json'
        first = FrozenFeatureReader(path, fixture_binding=self.cache.binding)
        self.cache.put('a', self.arrays, input_sha256='a' * 64)
        self.cache.mark_complete(['a'])
        second = FrozenFeatureReader(path, fixture_binding=self.cache.binding)
        self.assertNotEqual(first.identity, second.identity)
        self.assertNotEqual(first.manifest_sha256, second.manifest_sha256)

    def test_core_coverage_gate_rejects_unlearnable_head_without_filling_labels(self):
        self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        self.cache.mark_complete(['a'])
        path = self.relative + '/manifest.json'
        coverage = audit_supervision(path, fixture_binding=self.cache.binding)
        self.assertEqual(coverage['physical']['vibrato_rate_hz']['nonzero_frames'], 0)
        self.assertGreater(coverage['physical']['jaw_lip_aperture']['nonzero_frames'], 0)
        with self.assertRaisesRegex(ValueError, '核心头.*vibrato_rate_hz'):
            audit_supervision(path, fixture_binding=self.cache.binding, require_core_support=True)

    def test_fixture_binding_must_be_chosen_explicitly(self):
        self.cache.put('a', self.arrays, input_sha256=self.input_sha)
        self.cache.mark_complete(['a'])
        with self.assertRaisesRegex(ValueError, '当前 producer'):
            load_manifest(self.relative + '/manifest.json')
        self.assertTrue(load_manifest(self.relative + '/manifest.json', fixture_binding=self.cache.binding)['complete'])


    def test_formal_reader_default_rejects_core_head_with_zero_support(self):
        self._formal_cache()
        path = self.relative + '/formal/manifest.json'
        with self.assertRaisesRegex(ValueError, '核心头.*vibrato_rate_hz'):
            FrozenFeatureReader(path)
        # 统计模式可读取真实缺失情况，不能用其绕过正式 Dataset 的默认门禁。
        coverage = audit_supervision(path, require_core_support=False)
        self.assertEqual(coverage['physical']['vibrato_rate_hz']['nonzero_frames'], 0)



class TestV3PreprocessingPublicAndRawCSV(unittest.TestCase):
    def test_only_v3_entrypoints_and_removed_modules_are_unimportable(self):
        import importlib.util
        import preprocessing
        from preprocessing import pipeline, prepare_analysis
        from preprocessing.v3_cache import prepare_cache
        self.assertIs(pipeline.prepare, pipeline.prepare_registered)
        self.assertIs(prepare_analysis.prepare, pipeline.prepare_registered)
        self.assertIs(preprocessing.extract_features, extract_features)
        self.assertFalse(hasattr(pipeline, '_GENERATOR'))
        from preprocessing import parallel
        self.assertFalse(hasattr(parallel, 'SerializedPitch'))
        for name in ('articulation_store', 'bgy_identity_revision', 'indexed_cache',
                     'migrate_indexed', 'migrate_supervision', 'periodicity', 'pitch', 'recovery_cache'):
            with self.subTest(name=name):
                self.assertIsNone(importlib.util.find_spec('preprocessing.' + name))

    def test_raw_csv_tables_use_complete_catalogue_before_limiting_audio(self):
        import csv
        import soundfile as sf
        from preprocessing.pipeline import prepare_from_csv
        parent = PROJECT_ROOT / 'artifacts' / 'test_v3_preprocessing'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='csv_', dir=parent) as temp:
            root = Path(temp)
            raw = root / 'raw'
            (raw / 'wavs').mkdir(parents=True)
            for name in ('a', 'b'):
                sf.write(raw / 'wavs' / (name + '.wav'), fixture()['waveform'], 44100, subtype='FLOAT')
            with (raw / 'transcriptions.csv').open('w', encoding='utf-8', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['name', 'ph_seq', 'ph_dur', 'ph_num', 'note_seq', 'note_dur'])
                writer.writerow(['a', 'a b', '1.2 1.2', '2', 'A3', '2.4'])
                writer.writerow(['b', 'q z', '1.2 1.2', '2', 'A3', '2.4'])
            config = root / 'sources.yaml'
            import yaml
            no_label = root / 'no_label'
            no_label.mkdir()
            # 原始 CSV 的根在门禁的 full_label/<dataset_name> 下；所有写入留在 artifacts。
            full = root / 'full_label'
            full.mkdir()
            raw.rename(full / 'raw_fixture')
            source = full / 'raw_fixture'
            dictionary = root / 'fixture_dictionary.txt'
            dictionary.write_text('a\ta\nb\tb\nq\tq\nz\tz\n', encoding='utf-8')
            cfg = {'schema_version': 3, 'test_only': True,
                'dictionaries': {'en': dictionary.relative_to(PROJECT_ROOT).as_posix()},
                'data_roots': {'full_label': full.relative_to(PROJECT_ROOT).as_posix(),
                    'auto_vocal2midi2': no_label.relative_to(PROJECT_ROOT).as_posix()},
                'datasets': [{'dataset_name': 'raw_fixture', 'label_mode': 'full_label',
                    'stages': ['pretrain'], 'quality_tier': 'standard',
                    'speaker': 'explicit_singer', 'language': 'en', 'test_prefixes': ['b']}]}
            config.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            with mock.patch('preprocessing.pipeline.prepare_cache', return_value={'schema_version': 3}) as prepare:
                prepare_from_csv(config.relative_to(PROJECT_ROOT).as_posix(),
                    output_dir=(root / 'cache').relative_to(PROJECT_ROOT).as_posix(), stage='pretrain', limit=1)
            records = prepare.call_args.args[0]
            tables = prepare.call_args.kwargs['tables']
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]['split'], 'train')
            self.assertEqual(set(tables['vocabulary']), {'<pad>', 'AP', 'SP', 'en:a', 'en:b', 'en:q', 'en:z'})
            self.assertEqual(tables['speakers'], {'explicit_singer': 0})
            self.assertTrue(records[0]['alignment']['frame_mask'].all())
            self.assertFalse(records[0]['source_record']['group_identity_verified'])

    def test_dataset_recipe_rejects_old_schema_and_old_root_format(self):
        from preprocessing.dataset_config import load_sources
        parent = PROJECT_ROOT / 'artifacts' / 'test_v3_preprocessing'
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='recipe_', dir=parent) as temp:
            path = Path(temp) / 'sources.yaml'
            for text in (
                'schema_version: 2\ndatasets: [{raw_data_dir: data/raw, speaker: s, language: en}]\n',
                'schema_version: 3\ndatasets: [{root: data/raw, speaker: s, language: en}]\n'):
                with self.subTest(text=text):
                    path.write_text(text, encoding='utf-8')
                    with self.assertRaises(ValueError):
                        load_sources(path.relative_to(PROJECT_ROOT).as_posix())

    def test_parallel_basis_preserves_order(self):
        from preprocessing.parallel import ordered_bounded_map
        self.assertEqual(list(ordered_bounded_map(lambda x: x*x, range(12), 3)), [x*x for x in range(12)])
        with self.assertRaises(ValueError):
            list(ordered_bounded_map(lambda x: x, [1], 0))

    def test_event_alignment_keeps_source_phase_in_trimmed_sustain(self):
        from preprocessing.v3_features import alignment_from_events
        phone = [{'start': 0., 'end': 2., 'duration': 2., 'label': 'a'}]
        note = [{'start': 0., 'end': 2., 'duration': 2., 'rest': False, 'midi': 57.}]
        result = alignment_from_events(phone, note, num_samples=22050, vocabulary={'en:a': 1},
            speaker_id=0, language_id=0, language='en', time_offset_s=1.)
        self.assertAlmostEqual(float(result['note_phase'][0]), .5)
        self.assertAlmostEqual(float(result['phone_phase'][0]), .5)
        self.assertTrue(result['frame_mask'].all())

    def test_event_alignment_clamps_boundary_float_error_into_unit_interval(self):
        """事件起点在 1e-10 容差内略晚于帧时间时，相位必须夹紧在 [0, 1] 内。"""
        from preprocessing.v3_features import alignment_from_events
        frame_time = 10 * 512 / 44100
        eps = 5e-11
        phone = [
            {'start': 0., 'end': frame_time + eps, 'duration': frame_time + eps, 'label': 'a'},
            {'start': frame_time + eps, 'end': 1.0, 'duration': 1.0 - (frame_time + eps), 'label': 'a'},
        ]
        note = [
            {'start': 0., 'end': frame_time + eps, 'duration': frame_time + eps, 'rest': False, 'midi': 60.},
            {'start': frame_time + eps, 'end': 1.0, 'duration': 1.0 - (frame_time + eps), 'rest': False, 'midi': 60.},
        ]
        result = alignment_from_events(phone, note, num_samples=44100, vocabulary={'en:a': 1},
            speaker_id=0, language_id=0, language='en')
        self.assertGreaterEqual(float(result['phone_phase'].min()), 0.0)
        self.assertLessEqual(float(result['phone_phase'].max()), 1.0)
        self.assertGreaterEqual(float(result['note_phase'].min()), 0.0)
        self.assertLessEqual(float(result['note_phase'].max()), 1.0)
        self.assertEqual(float(result['phone_phase'][10]), 0.0)
        self.assertEqual(float(result['note_phase'][10]), 0.0)



if __name__ == '__main__':
    unittest.main(verbosity=2)
