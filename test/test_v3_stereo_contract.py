"""显式声道策略的专项回归：双声道 mean、拒绝、身份绑定及可恢复缓存。

生产输入只读；所有合成 WAV/测试注册/事务缓存位于 artifacts。真实 Myun
测试只读取同一密封副本的 0.25/0.5/1 秒前缀，核对 mean -> resample -> mel
前端等值与副本 SHA 不变，不宣称执行了真实 RMVPE、分析器或自动标注模型验收。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from preprocessing.v3_contract import PROJECT_ROOT, canonical_json, resample_waveform
from preprocessing.v3_cache import (prepare_cache, _channel_conversion_contract,
    _mix_channels_to_mono, _normalize_channel_policy, FrozenFeatureReader)
from preprocessing.v3_features import extract_features as real_extract_features
from preprocessing.pipeline import prepare_registered
from utils.audio import AudioSpec, MelSpectrogram
from test.test_v3_preprocessing import fixture, TABLES, refresh_test_binding_digests
import test.test_v3_preprocessing_registry as registry_fixture
from test.test_v3_original_fixture import original_item, original_fixture_guard, verify_original_fixtures


class TestV3StereoMixContract(unittest.TestCase):
    def test_explicit_mean_is_equal_weight_and_preserves_amplitude(self):
        stereo = np.array([[.8, -.4], [-.2, .6], [.4, .4]], np.float32)
        mono, conversion = _mix_channels_to_mono(stereo, 'mean')
        expected = ((stereo[:, 0].astype(np.float64) + stereo[:, 1]) / 2).astype(np.float32)
        np.testing.assert_array_equal(mono, expected)
        self.assertEqual(conversion['weights'], [.5, .5])
        self.assertEqual(conversion['source_channels'], 2)
        self.assertEqual(conversion['output_channels'], 1)
        self.assertEqual(conversion['operation'], 'equal_weight_arithmetic_mean')
        self.assertEqual(conversion['processing_order'], 'decode_then_mix_then_resample_then_segment')
        self.assertFalse(np.shares_memory(mono, stereo))

    def test_default_and_explicit_reject_refuse_multichannel(self):
        stereo = np.ones((20, 2), np.float32)
        with self.assertRaisesRegex(ValueError, 'channel_policy=mean'):
            _mix_channels_to_mono(stereo)
        with self.assertRaisesRegex(ValueError, 'channel_policy=mean'):
            _mix_channels_to_mono(stereo, 'reject')

    def test_mono_values_are_unchanged_for_both_policies(self):
        mono = np.linspace(-.9, .9, 30, dtype=np.float32)
        for policy in ('reject', 'mean'):
            for shape in (mono, mono[:, None]):
                with self.subTest(policy=policy, shape=shape.shape):
                    actual, conversion = _mix_channels_to_mono(shape, policy)
                    np.testing.assert_array_equal(actual, mono)
                    self.assertEqual(conversion['operation'], 'identity')
                    self.assertEqual(conversion['policy'], policy)
                    self.assertEqual(conversion['weights'], [1.])

    def test_invalid_policy_and_nonfinite_or_empty_audio_fail(self):
        for policy in (None, '', True, 'mean_mono', 'left', 'Mean'):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                _normalize_channel_policy(policy)
        for wave in (np.empty((0, 2), np.float32), np.ones((3, 0), np.float32),
                     np.ones((2, 2, 2), np.float32), np.ones((3, 2), np.int16),
                     np.array([[np.nan, 1]], np.float32)):
            with self.subTest(shape=wave.shape), self.assertRaises(ValueError):
                _mix_channels_to_mono(wave, 'mean')


class TestV3StereoRegisteredPipeline(unittest.TestCase):
    def setUp(self):
        # 复用既有显式 test_only 根构造器；不继承其测试类，避免重复运行其它用例。
        self.helper = registry_fixture.TestV3PreprocessingRegistry('runTest')
        self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)
        self.entry = self.helper.corpus(stages=['pretrain'], quality='standard')
        t = np.arange(48000 * 24 // 10, dtype=np.float64) / 48000
        self.stereo = np.column_stack((.12 * np.sin(2 * np.pi * 220 * t),
                                      .04 * np.cos(2 * np.pi * 440 * t))).astype(np.float32)
        self.audio = self.helper.full / 'target/wavs/train_a.wav'
        for name in ('train_a', 'valid_b'):
            sf.write(self.helper.full / 'target/wavs' / (name + '.wav'), self.stereo, 48000, subtype='FLOAT')

    def prepare(self):
        return prepare_registered(self.helper.save(), stage='pretrain',
            output_dir=self.helper.rel(self.helper.root / 'stereo_cache'), limit=1)

    def test_explicit_mean_passes_native_header_and_reaches_cache_with_audit_fields(self):
        self.entry['channel_policy'] = 'mean'
        before = hashlib.sha256(self.audio.read_bytes()).hexdigest()
        with mock.patch('preprocessing.pipeline.prepare_cache', return_value={'schema_version': 3}) as prepare:
            self.prepare()
        records = prepare.call_args.args[0]
        record = records[0]
        self.assertEqual(record['channel_policy'], 'mean')
        self.assertEqual(record['source_record']['channel_policy'], 'mean')
        self.assertEqual(record['source_record']['source_channels'], 2)
        self.assertEqual(record['source_record']['source_sample_rate'], 48000)
        self.assertEqual(record['source_record']['channel_conversion'], _channel_conversion_contract('mean', 2))
        self.assertEqual(prepare.call_args.kwargs['registry_binding']['channel_policies'], {'target': 'mean'})
        self.assertEqual(len(record['alignment']['frame_mask']), (len(self.stereo) * 44100 // 48000) // 512)
        self.assertEqual(hashlib.sha256(self.audio.read_bytes()).hexdigest(), before)

    def test_default_and_explicit_reject_stop_before_cache_or_models(self):
        for policy in (None, 'reject'):
            if policy is None:
                self.entry.pop('channel_policy', None)
            else:
                self.entry['channel_policy'] = policy
            with self.subTest(policy=policy), mock.patch('preprocessing.pipeline.prepare_cache') as prepare:
                with self.assertRaisesRegex(ValueError, 'channel_policy=mean'):
                    self.prepare()
                prepare.assert_not_called()

    def test_auto_source_receives_unchanged_explicit_policy(self):
        from preprocessing.pipeline import _collect_catalogue
        from preprocessing.dataset_registry import scan_registry
        self.entry['channel_policy'] = 'mean'
        source = scan_registry(self.helper.save())['datasets'][0]
        source['label_mode'] = 'auto_vocal2midi2'
        source['auto_labeling'] = {'unchanged_contract_marker': 'original_options'}
        class Captured(Exception):
            pass
        label = mock.Mock(side_effect=Captured)
        with self.assertRaises(Captured):
            _collect_catalogue([source], 'artifacts/v3_stereo_contract/auto_contract_fixture', auto_labeler=label)
        self.assertEqual(label.call_args.args[0]['channel_policy'], 'mean')
        self.assertEqual(label.call_args.args[1], source['auto_labeling'])
        self.assertEqual(source['channel_policy'], 'mean')


class TestV3StereoCacheResume(unittest.TestCase):
    def setUp(self):
        parent = Path('artifacts/v3_stereo_contract/test_runs')
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='cache_', dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        if self.root.is_absolute():
            self.root = self.root.relative_to(PROJECT_ROOT)
        self.audio = self.root / 'stereo.wav'
        t = np.arange(115200, dtype=np.float64) / 48000
        self.stereo = np.column_stack((.12 * np.sin(2 * np.pi * 220 * t),
                                      .04 * np.cos(2 * np.pi * 440 * t))).astype(np.float32)
        sf.write(self.audio, self.stereo, 48000, subtype='FLOAT')
        self.record = {'uid': 'stereo:one', 'audio': self.audio.as_posix(),
            'alignment': fixture()['alignment'], 'channel_policy': 'mean', 'split': 'train',
            'dataset_name': 'stereo_fixture', 'label_mode': 'full_label',
            'quality_tier': 'standard', 'stages': ['pretrain'], 'source_record': {'origin': 'unit_fixture'}}
        self.output = (self.root / 'cache').as_posix()
        self.captured = []
        self.producer = {'test_only': 'stereo_transaction_fixture',
                         'models': {'rmvpe': {'model': 'checkpoints/rmvpe/model.pt'}}}
        self.rmvpe = mock.Mock()
        self.rmvpe.binding = {'model': 'checkpoints/rmvpe/model.pt'}
        self.rmvpe.binding_for.side_effect = lambda hop, sr: {'model': 'checkpoints/rmvpe/model.pt'}
        self.rmvpe.extract.side_effect = lambda wave, sr, frames, hop, target_sr: (
            np.full(frames, 220, np.float32), np.ones(frames, bool))
        self.producer_patch = mock.patch('preprocessing.v3_cache.producer_binding',
            side_effect=lambda **kwargs: deepcopy(self.producer))
        self.producer_patch.start(); self.addCleanup(self.producer_patch.stop)
        self.feature_patch = mock.patch('preprocessing.v3_cache.extract_features', side_effect=self.features)
        self.feature_mock = self.feature_patch.start(); self.addCleanup(self.feature_patch.stop)

    def features(self, waveform, sample_rate, **kwargs):
        self.captured.append(np.asarray(waveform).copy())
        data = fixture(seconds=len(waveform) / sample_rate)
        for key in ('waveform', 'sample_rate', 'alignment', 'rmvpe', 'mel'):
            data.pop(key)
        # 观察值与F0是明确单元夹具；wave/mel使用真实mean与真实DSP，不伪造谱图。
        # 夹具已显式提供观察值；不让占位对象冒充真实分析器合同。
        kwargs['analyzer'] = None
        # 即便缓存注入生产分离器，本单元门禁也显式使用夹具替身，不加载真实 VR。
        kwargs['vr_separator'] = data.pop('vr_separator')
        return real_extract_features(waveform, sample_rate, **data, **kwargs)

    def prepare(self, records=None):
        return prepare_cache(records or [self.record], self.output, dataset_stage='pretrain',
            tables=TABLES, analyzer=object(), rmvpe_extractor=self.rmvpe)

    def manifest(self):
        return json.loads((self.root / 'cache/manifest.json').read_bytes())

    def test_full_mean_resample_and_cached_mel_match_explicit_reference(self):
        original = self.audio.read_bytes()
        result = self.prepare()
        self.assertEqual((result['generated'], result['reused']), (1, 0))
        reference = ((self.stereo[:, 0].astype(np.float64) + self.stereo[:, 1]) / 2).astype(np.float32)
        reference = resample_waveform(reference, 48000, 44100)
        np.testing.assert_array_equal(self.captured[0], reference)
        document = self.manifest()
        reader = FrozenFeatureReader((self.root / 'cache/manifest.json').as_posix(),
            fixture_binding=document['binding'], require_core_support=False)
        with torch.inference_mode():
            mel = MelSpectrogram(AudioSpec())(torch.from_numpy(reference)[None])[0].numpy()
        np.testing.assert_array_equal(reader[0]['mel'], mel)
        np.testing.assert_array_equal(reader[0]['waveform'], reference)
        entry = document['items']['stereo:one']
        self.assertEqual(entry['source_record']['channel_policy'], 'mean')
        self.assertEqual(entry['source_record']['source_channels'], 2)
        self.assertEqual(entry['source_record']['source_sample_rate'], 48000)
        self.assertEqual(entry['provenance']['channel_conversion']['weights'], [.5, .5])
        self.assertEqual(document['binding']['channel_policies'], ['mean'])
        self.assertEqual(document['binding']['settings']['channel_conversion_revision'], 1)
        self.assertEqual(self.audio.read_bytes(), original)

    def test_matching_policy_resume_reuses_without_mixing_or_models_again(self):
        self.prepare()
        prior = self.manifest()
        self.feature_mock.side_effect = AssertionError('恢复不能重复提特征')
        self.rmvpe.extract.side_effect = AssertionError('恢复不能重复RMVPE')
        with mock.patch('preprocessing.v3_cache._mix_channels_to_mono', side_effect=AssertionError('恢复不能重复混音')):
            resumed = self.prepare()
        self.assertEqual((resumed['generated'], resumed['reused']), (0, 1))
        self.assertEqual(self.manifest()['items']['stereo:one']['input_sha256'], prior['items']['stereo:one']['input_sha256'])
        self.assertTrue(self.manifest()['complete'])

    def test_policy_change_and_legacy_missing_policy_binding_cannot_reuse(self):
        self.prepare()
        original = (self.root / 'cache/manifest.json').read_bytes()
        self.record['channel_policy'] = 'reject'
        with self.assertRaisesRegex(ValueError, '绑定变化'):
            self.prepare()
        self.assertEqual((self.root / 'cache/manifest.json').read_bytes(), original)
        self.record['channel_policy'] = 'mean'
        # 模拟旧版在同一policy下没有记录转换合同，但其它摘要均自洽的缓存。
        legacy = self.manifest()
        legacy['binding'].pop('channel_policies')
        legacy['binding']['settings'].pop('channel_conversion_revision')
        refresh_test_binding_digests(legacy)
        (self.root / 'cache/manifest.json').write_text(canonical_json(legacy), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '绑定变化'):
            self.prepare()

    def test_default_and_reject_refuse_stereo_before_extract(self):
        self.record.pop('channel_policy')
        for policy in (None, 'reject'):
            if policy is not None:
                self.record['channel_policy'] = policy
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, 'channel_policy=mean'):
                self.prepare()
            self.feature_mock.assert_not_called()
            self.rmvpe.extract.assert_not_called()

    def test_conflicting_source_policy_or_header_cannot_be_silently_overwritten(self):
        self.record['source_record']['channel_policy'] = 'reject'
        with self.assertRaisesRegex(ValueError, '不一致'):
            self.prepare()
        self.record['source_record'] = {'source_channels': 1}
        with self.assertRaisesRegex(ValueError, '实际原WAV不同'):
            self.prepare()
        self.feature_mock.assert_not_called()

    def test_conversion_precedes_common_resampling_and_segment_crop(self):
        self.record['segment'] = {'sample_rate': 44100, 'start_sample': 4410, 'end_sample': 105840}
        self.record['alignment'] = fixture(seconds=2.3)['alignment']
        self.prepare()
        reference = np.mean(self.stereo, axis=1, dtype=np.float64).astype(np.float32)
        reference = resample_waveform(reference, 48000, 44100)[4410:105840]
        np.testing.assert_array_equal(self.captured[0], reference)

    def test_interrupted_second_item_recovers_first_commit_and_finishes(self):
        second = deepcopy(self.record)
        second['uid'] = 'stereo:two'
        second_audio = self.root / 'second.wav'
        sf.write(second_audio, self.stereo * .7, 48000, subtype='FLOAT')
        second['audio'] = second_audio.as_posix()
        real_features = self.features
        calls = 0
        def interrupt(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError('模拟第二条中断')
            return real_features(*args, **kwargs)
        self.feature_mock.side_effect = interrupt
        with self.assertRaisesRegex(RuntimeError, '第二条中断'):
            self.prepare([self.record, second])
        self.assertFalse(self.manifest()['complete'])
        self.assertEqual(set(self.manifest()['items']), {'stereo:one'})
        self.feature_mock.side_effect = real_features
        self.rmvpe.extract.reset_mock()
        recovered = self.prepare([self.record, second])
        self.assertEqual((recovered['generated'], recovered['reused']), (1, 1))
        self.assertEqual(self.rmvpe.extract.call_count, 1)
        self.assertTrue(self.manifest()['complete'])

    def test_same_policy_can_append_more_uids_without_invalidating_existing_rows(self):
        self.prepare()
        second = deepcopy(self.record); second['uid'] = 'stereo:two'
        appended = self.prepare([self.record, second])
        self.assertEqual((appended['generated'], appended['reused']), (1, 1))
        self.assertEqual(set(self.manifest()['items']), {'stereo:one', 'stereo:two'})


class TestV3StereoRealMyunFrontend(unittest.TestCase):
    @original_fixture_guard()
    def test_three_real_myun_prefixes_mean_resample_mel_are_bitwise_equal(self):
        # 保留 preflight 使用的历史测试 ID；总预算现只允许一条共用 Myun 原音。
        # 对同一副本的三个前缀重复验证 mean/resample/mel，不能再新增三个原音。
        results = []
        original = original_item('myun_stereo')
        for seconds in (.25, .5, 1.):
            source = Path(original['copied_audio'])
            before = hashlib.sha256(source.read_bytes()).hexdigest()
            info = sf.info(source)
            self.assertEqual((info.samplerate, info.channels, info.subtype), (48000, 2, 'PCM_24'))
            stereo, rate = sf.read(source, frames=round(info.samplerate * seconds), dtype='float32', always_2d=True)
            actual, conversion = _mix_channels_to_mono(stereo, 'mean')
            reference = ((stereo[:, 0].astype(np.float64) + stereo[:, 1].astype(np.float64)) / 2).astype(np.float32)
            np.testing.assert_array_equal(actual, reference)
            actual = resample_waveform(actual, rate, 44100)
            reference = resample_waveform(reference, rate, 44100)
            np.testing.assert_array_equal(actual, reference)
            mel_frontend = MelSpectrogram(AudioSpec())
            with torch.inference_mode():
                actual_mel = mel_frontend(torch.from_numpy(actual)[None])[0].numpy()
                reference_mel = mel_frontend(torch.from_numpy(reference)[None])[0].numpy()
            np.testing.assert_array_equal(actual_mel, reference_mel)
            after = hashlib.sha256(source.read_bytes()).hexdigest()
            self.assertEqual(before, after)
            results.append({'source': source.as_posix(), 'original_source': original['source_audio'],
                'prefix_seconds': seconds, 'source_sha256_before': before,
                'source_sha256_after': after, 'source_sample_rate': rate, 'source_channels': 2,
                'source_frames_read': len(stereo), 'output_samples': len(actual),
                'mel_shape': list(actual_mel.shape), 'max_abs_wave_difference': float(np.max(np.abs(actual-reference))),
                'max_abs_mel_difference': float(np.max(np.abs(actual_mel-reference_mel))),
                'channel_conversion': conversion, 'input_copy_unchanged': True})
        fixture = verify_original_fixtures()
        root = Path('artifacts/v3_stereo_contract'); root.mkdir(parents=True, exist_ok=True)
        receipt = {'schema_version': 3, 'passed': True,
            'fixture_mode': fixture['fixture_mode'], 'input_scope': 'immutable_test_copies',
            'scope': fixture['scope'], 'origin_sha256': fixture['origin_sha256'],
            'external_source_updates': fixture['external_source_updates'],
            'input_copies_unchanged': True, 'measurement_scope': '单一共用Myun原音的0.25/0.5/1秒三个前缀；mean/resample/mel逐值等值；原WAV未改写',
            'model_inference_performed': False, 'items': results}
        (root / 'real_myun_frontend.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
