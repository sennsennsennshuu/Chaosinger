"""空 data 根下的真实 fixture 准备与登记回归；仅文件/标签解析，不加载模型。"""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import soundfile as sf

from preprocessing.adapters import iter_dataset
from preprocessing.dataset_registry import scan_registry, select_registered, validate_sample_identity
from test.test_v3_original_fixture import (FIXTURE_ROOT, ORIGINALS, original_item,
    original_fixture_guard, prepare_original_fixtures, verify_original_fixtures)


class OriginalFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = prepare_original_fixtures()
        cls.addClassCleanup(verify_original_fixtures)

    def test_only_three_byte_exact_originals_with_zh_ja_and_stereo(self):
        import csv
        import json
        from test.test_v3_original_fixture import ORIGIN_SHA256, SEALED_CSV_SHA256, fixture_mode

        # 两种模式均先验证不可变 origin、三份 WAV 和唯一原行 CSV；模式只决定实时源策略。
        verified = verify_original_fixtures()
        mode = fixture_mode()
        self.assertEqual(verified['fixture_mode'], mode)
        self.assertEqual(verified['origin_sha256'], ORIGIN_SHA256)
        self.assertEqual(hashlib.sha256((FIXTURE_ROOT / 'origin.json').read_bytes()).hexdigest(), ORIGIN_SHA256)
        self.assertTrue(verified['copied_audio_verified'])
        self.assertTrue(verified['copied_csv_verified'])
        self.assertEqual(verified['scope'], 'immutable_test_copies_not_live_dataset' if mode == 'frozen'
                         else 'live_sources_and_immutable_test_copies')
        if mode == 'strict':
            self.assertEqual(verified['external_source_updates'], [])
        self.assertEqual(len(ORIGINALS), 3)
        self.assertEqual(len(list(FIXTURE_ROOT.rglob('*.wav'))), 3)
        self.assertEqual({item['role'] for item in verified['items']},
                         {'asr_zh', 'asr_ja', 'myun_stereo'})
        self.assertEqual({item['language'] for item in verified['items']}, {'zh', 'ja'})
        for item in verified['items']:
            with self.subTest(role=item['role']):
                self.assertTrue(item['source_audio'].startswith('../v3/data/full_label/'))
                self.assertTrue(item['copied_audio'].startswith(FIXTURE_ROOT.as_posix() + '/'))
                copied = Path(item['copied_audio'])
                copied_sha = hashlib.sha256(copied.read_bytes()).hexdigest()
                # frozen 只承认密封快照，不把其它会话对实时源的合法更新误判为副本损坏。
                self.assertEqual(copied_sha, item['source_identity']['sha256'])
                if mode == 'strict':
                    self.assertEqual(copied_sha, hashlib.sha256(Path(item['source_audio']).read_bytes()).hexdigest())
                copied_csv = copied.parent.parent / 'transcriptions.csv'
                self.assertEqual(hashlib.sha256(copied_csv.read_bytes()).hexdigest(), SEALED_CSV_SHA256[item['role']])
                with copied_csv.open(encoding='utf-8-sig', newline='') as stream:
                    self.assertEqual(list(csv.DictReader(stream)), [item['selected_row']])
                info = sf.info(copied)
                self.assertLessEqual(info.duration, 4.)
                self.assertEqual(info.channels, item['channels'])
                self.assertEqual(info.frames, item['frames'])
        stereo = original_item('myun_stereo')
        self.assertEqual((stereo['sample_rate'], stereo['channels'], stereo['subtype']), (48000, 2, 'PCM_24'))
        # 仅输出内存审计结果，不改 origin/receipt；frozen 不签发 inputs_unchanged 声明。
        audit = {key: verified[key] for key in ('fixture_mode', 'scope', 'origin_sha256',
                 'copied_audio_verified', 'copied_csv_verified', 'external_source_updates')}
        if mode == 'strict':
            audit['inputs_unchanged'] = True
        print(json.dumps({'original_fixture_verification': audit}, ensure_ascii=False, sort_keys=True))

    def test_prepare_is_idempotent_and_keeps_existing_copy_timestamps(self):
        before = {item['copied_audio']: Path(item['copied_audio']).stat().st_mtime_ns
                  for item in self.receipt['items']}
        self.assertEqual(prepare_original_fixtures(), self.receipt)
        self.assertEqual(verify_original_fixtures(), self.receipt)
        after = {name: Path(name).stat().st_mtime_ns for name in before}
        self.assertEqual(before, after)

    def test_original_guard_checks_failure_path(self):
        from test import test_v3_original_fixture as helper
        with mock.patch.object(helper, 'verify_original_fixtures', wraps=helper.verify_original_fixtures) as verify:
            with self.assertRaisesRegex(RuntimeError, 'intentional'):
                with original_fixture_guard():
                    raise RuntimeError('intentional gate failure')
        # prepare 的复用路径会先验一次，finally 再验一次；异常不能跳过最终 SHA 核验。
        self.assertGreaterEqual(verify.call_count, 2)

    def test_full_real_registry_uses_shared_files_and_current_dictionary_tables(self):
        import yaml
        from test.test_v3_preprocessing_real import _real_source_fixture
        # 如果 fixture 准备意外开始加载任何大模型，直接失败，避免轻量测试占用主代理资源。
        with mock.patch('test.test_v3_preprocessing_real.V3Analyzer', side_effect=AssertionError('no model')):
            with mock.patch('test.test_v3_preprocessing_real.RMVPEExtractor', side_effect=AssertionError('no RMVPE')):
                config, tables, originals, origins = _real_source_fixture()
        registry = scan_registry(config)
        self.assertTrue(registry['test_only'])
        self.assertEqual(len(originals), 2)
        self.assertEqual({item['role'] for item in origins}, {'asr_ja', 'myun_stereo'})
        self.assertEqual(set(tables['speakers']), {'Amaboshi_CipherDB2', 'Myun_soft'})
        # 真实词典可合法新增语种；夹具仍必须保留当前正式词典的完整语言表，
        # 不能只因本轮两条原音均为日语就裁掉其它语种，也不固定历史四语种。
        policy = yaml.safe_load(Path('configs/dataset.yaml').read_text(encoding='utf-8'))
        expected_languages = set(policy['dictionaries'])
        self.assertTrue(expected_languages)
        self.assertEqual(set(tables['languages']), expected_languages)
        self.assertEqual(set(registry['phoneme_policy']['phonemes_by_language']), expected_languages)
        self.assertEqual(tables['dictionary_sha256'], registry['phoneme_policy']['dictionary_sha256'])
        self.assertEqual(tables['vocab_size'], len(set(tables['vocabulary'].values())))
        records = []
        for source in select_registered(registry, stage='finetune'):
            self.assertEqual(source['label_mode'], 'full_label')
            self.assertEqual(source['quality_tier'], 'standard')
            validate_sample_identity(source, dataset_stage='finetune')
            records.extend(iter_dataset(source))
        self.assertEqual(len(records), 2)
        self.assertEqual({row['audio'] for row in records}, {item['copied_audio'] for item in origins})
        self.assertEqual(len(list(FIXTURE_ROOT.rglob('*.wav'))), 3)

    def test_real_full_fixture_alignment_prepares_both_stages_without_models(self):
        from preprocessing.pipeline import prepare_registered
        from test.test_v3_preprocessing_real import _real_source_fixture
        config, tables, _, origins = _real_source_fixture()
        parent = Path('artifacts/flash_data_contract_worker/alignment_tests')
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as directory:
            root = Path(directory).resolve().relative_to(Path.cwd())
            for stage in ('pretrain', 'finetune'):
                # 保留真实原 CSV -> 事件 -> 帧级 alignment，只替换最终的重型特征提取器。
                with mock.patch('preprocessing.pipeline.prepare_cache', return_value={'schema_version': 3}) as cache:
                    result = prepare_registered(config, stage=stage, tables=tables,
                        output_dir=(root / stage).as_posix(), limit=2)
                records = cache.call_args.args[0]
                self.assertEqual(len(records), 2)
                self.assertEqual(result['splits'], {'train': 1, 'valid': 1, 'test': 0})
                self.assertEqual(cache.call_args.kwargs['dataset_stage'], stage)
                self.assertEqual({row['audio'] for row in records}, {item['copied_audio'] for item in origins})
                for row in records:
                    validate_sample_identity(row, dataset_stage=stage)
                    self.assertEqual(row['label_mode'], 'full_label')
                    self.assertEqual(row['quality_tier'], 'standard')
                    self.assertGreater(len(row['alignment']['frame_mask']), 0)
        verify_original_fixtures()

    def test_auto_gate_uses_only_shared_wave_and_pretrain_identity(self):
        from test import test_v3_auto_label as auto
        seen = []
        def capture(dataset, options, output, *, stage):
            validate_sample_identity(dataset, dataset_stage=stage)
            self.assertEqual(stage, 'pretrain')
            self.assertEqual(dataset['quality_tier'], 'standard')
            self.assertEqual(dataset['stages'], ['pretrain'])
            expected = original_item('asr_' + dataset['language'])
            self.assertEqual(dataset['audio_files'], [expected['copied_audio']])
            self.assertNotIn('selected_row', dataset)
            self.assertNotIn('text', dataset)
            seen.append(dataset['language'])
            return {'passed': False}
        # 拦截模型入口和回执写出，仅验证真实 gate 的准备参数，不执行 ASR 或签发假通过回执。
        with mock.patch.object(auto, 'auto_label_dataset', side_effect=capture):
            with mock.patch.object(auto, 'atomic_json'), mock.patch('builtins.print'):
                for language in ('zh', 'ja'):
                    self.assertEqual(auto.run_real_gate(language), 1)
        self.assertEqual(seen, ['zh', 'ja'])

    def test_historical_stereo_preflight_id_is_preserved(self):
        from test.test_v3_stereo_contract import TestV3StereoRealMyunFrontend
        method = 'test_three_real_myun_prefixes_mean_resample_mel_are_bitwise_equal'
        self.assertTrue(callable(getattr(TestV3StereoRealMyunFrontend, method)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
