"""真实原录音/原CSV -> artifacts门禁双根 -> RMVPE/ORT -> 双data回归。

只读取共享helper固定的三条完整原录音；两条原谱用于特征门禁，中文用于真实ASR，
不以旧库为默认数据源，不读取旧 features/analysis，不训练、不访问云端。
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import os
import json
from pathlib import Path
import time
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
import yaml

from preprocessing.v3_contract import (PROJECT_ROOT, V3Analyzer, ANALYZER_OUTPUTS, PITCH_OUTPUTS,
                                      sha256_file, canonical_json)
from preprocessing.v3_cache import (FrozenFeatureReader, load_manifest,
                                    validate_feature_arrays, producer_binding, audit_supervision, require_supervision_support, _atomic_write)
from basics.phonemes import build_vocabulary, phoneme_metadata, TABLE_NAMES, vocabulary_size
from preprocessing.dataset_registry import scan_registry
from preprocessing.pipeline import prepare_registered
from preprocessing.rmvpe import RMVPEExtractor
from test.test_v3_original_fixture import (FIXTURE_ROOT, prepare_original_fixtures,
    original_item, original_fixture_guard, verify_original_fixtures)

# 每个真实生成器/合同版本使用独立门禁目录，既能续跑，也不会覆盖旧快照。
GATE_ROOT = 'artifacts/v3_preprocessing_dualtrack/cache_' + hashlib.sha256(
    canonical_json(producer_binding()).encode('utf-8')).hexdigest()[:12]


RAW_GATE = FIXTURE_ROOT.as_posix()


def _relative(path):
    return Path(os.path.relpath(path, PROJECT_ROOT)).as_posix()


def _write_if_changed(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != payload:
        _atomic_write(path, payload)


def _real_source_fixture():
    """从共用 helper 取日文与 Myun 原谱，不复制额外 WAV、不读取任何 v2 文件。"""
    receipt = prepare_original_fixtures()
    root = FIXTURE_ROOT
    full_items = [item for item in receipt['items'] if item['track'] == 'full_label']
    policy_config = yaml.safe_load(Path('configs/dataset.yaml').read_text(encoding='utf-8'))
    origin = root / 'origin.json'
    entries = []
    for item in full_items:
        entries.append({'dataset_name': item['dataset_name'], 'label_mode': 'full_label',
            'quality_tier': 'standard', 'stages': ['pretrain', 'finetune'],
            'speaker': item['speaker'], 'language': item['language'],
            'channel_policy': item['channel_policy'], 'audio_dir': 'raw/wavs',
            'transcriptions': 'raw/transcriptions.csv',
            'test_prefixes': [item['name']] if item['role'] == 'myun_stereo' else [],
            'group': {'mode': 'recording', 'namespace': item['speaker'], 'verified_song_identity': False,
                      'assumption': '仅保留选定原录音分组，不声称已核验歌曲身份'},
            'source_identity': {'file': origin.as_posix(), 'sha256': sha256_file(origin)}})
    config = {'schema_version': 3, 'test_only': True,
        'preprocessing': {'vr_device': 'cpu'},
        **{k: policy_config[k] for k in ('dictionaries', 'global_phonemes', 'merged_phoneme_groups',
                                        'stage_label_modes', 'quality_tiers') if k in policy_config},
        'data_roots': {'full_label': (root / 'full_label').as_posix(),
                       'auto_vocal2midi2': (root / 'no_label').as_posix()},
        'datasets': entries}
    config_file = root / 'datasets.yaml'
    _write_if_changed(config_file, yaml.safe_dump(config, allow_unicode=True, sort_keys=False).encode('utf-8'))
    # 全词典重建合法词表与完整语言表；歌手表只含本轮两条真实来源，不继承旧缓存 ID。
    policy = scan_registry(config_file.as_posix())['phoneme_policy']
    vocabulary = build_vocabulary(policy['phonemes_by_language'], policy['global_phonemes'], policy['merged_phoneme_groups'])
    tables = {'speakers': {name: index for index, name in enumerate(sorted({item['speaker'] for item in full_items}))},
              'languages': {name: index for index, name in enumerate(sorted(policy['phonemes_by_language']))}}
    tables.update(vocabulary=vocabulary, **phoneme_metadata(vocabulary, policy['global_phonemes'],
        policy['merged_phoneme_groups'], policy['dictionary_sha256']))
    return config_file.as_posix(), tables, [Path(item['copied_audio']) for item in full_items], full_items


@lru_cache(maxsize=1)
@original_fixture_guard()
def _prepared_real_gate():
    """真实CPU模型只构造一次；测试重跑走 SHA 续跑，不重复长语料分析。"""
    import torch
    torch.set_num_threads(2)
    config, tables, inputs, origins = _real_source_fixture()
    fixture_before = verify_original_fixtures()
    before = {str(path): (sha256_file(path), path.stat().st_size, path.stat().st_mtime_ns, path.stat().st_ctime_ns) for path in inputs}
    analyzer, rmvpe = V3Analyzer(cpu_threads=2), RMVPEExtractor(device='cpu', cpu_threads=2)
    start = time.monotonic()
    result = prepare_registered(config, stage='pretrain', output_dir=GATE_ROOT,
        tables=tables, limit=2, analyzer=analyzer, rmvpe_extractor=rmvpe)
    after = {str(path): (sha256_file(path), path.stat().st_size, path.stat().st_mtime_ns, path.stat().st_ctime_ns) for path in inputs}
    if before != after:
        raise AssertionError('实际测试副本SHA/文件身份发生变化')
    fixture_after = verify_original_fixtures()
    return {'result': result, 'config': config, 'tables': tables, 'origins': origins,
        'inputs': before, 'fixture': fixture_after,
        'historical_source_metadata': [
            {key: item[key] for key in ('role', 'source_audio', 'source_csv', 'source_identity', 'csv_identity')}
            for item in fixture_before['items']],
        'analyzer': analyzer, 'rmvpe': rmvpe, 'elapsed_seconds': time.monotonic() - start}


class TestV3PreprocessingRealONNX(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_original_fixtures()
        cls.addClassCleanup(verify_original_fixtures)
        cls.analyzer = V3Analyzer(cpu_threads=2)

    def test_session_fetch_whitelist_and_true_output_masks(self):
        class Spy:
            def __init__(self, session):
                self.session, self.calls = session, []
            def run(self, names, inputs, run_options):
                self.calls.append(tuple(names))
                return self.session.run(names, inputs, run_options)
        original = self.analyzer.sessions
        spies = [(Spy(session), names) for session, names in original]
        self.analyzer.sessions = spies
        self.addCleanup(setattr, self.analyzer, 'sessions', original)
        sr = 44100
        t = np.arange(sr) / sr
        wave = (.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        result = self.analyzer.observe(wave, sr)
        self.assertEqual(spies[0][0].calls, [ANALYZER_OUTPUTS])
        self.assertEqual(spies[1][0].calls, [PITCH_OUTPUTS])
        self.assertEqual(result['observations'].shape, (101, 119))
        self.assertTrue(np.isnan(result['observations'][:, 3:5]).all())
        self.assertFalse(result['quality_scores'][:, 3:5].any())
        self.assertEqual(set(result), {'observations', 'quality_scores', 'valid_frames', 'pitch'})
        self.assertEqual(set(result['pitch']), set(PITCH_OUTPUTS))

    def test_whole_vs_context_chunks_real_ort(self):
        sr = 44100
        t = np.arange(sr * 7) / sr
        wave = ((.08 + .02 * np.sin(t * 2)) * np.sin(2 * np.pi * (180 * t + 20 * t * t))).astype(np.float32)
        prior = self.analyzer.chunk_frames
        self.addCleanup(setattr, self.analyzer, 'chunk_frames', prior)
        self.analyzer.chunk_frames = 10000
        whole = self.analyzer.observe(wave, sr)
        self.analyzer.chunk_frames = 125
        chunks = self.analyzer.observe(wave, sr)
        available = self.analyzer.contract.available
        np.testing.assert_allclose(whole['observations'][:, available], chunks['observations'][:, available], rtol=3e-4, atol=3e-4)
        np.testing.assert_allclose(whole['quality_scores'], chunks['quality_scores'], rtol=3e-4, atol=3e-4)
        for name in PITCH_OUTPUTS:
            np.testing.assert_allclose(whole['pitch'][name], chunks['pitch'][name], rtol=3e-4, atol=2e-3)

    @mock.patch('preprocessing.dataset_registry.resolve_prelabeled_no_label', return_value=None)
    def test_real_dual_tracks_via_formal_registered_pipeline(self, _prelabeled):
        # 密封原音夹具保留审计 CSV；本项明确走真实 ASR，不借现成标注捷径。
        # 正式双轨入口仅引用统一 helper 的日文 full 与中文 auto 副本，不额外复制原 WAV。
        _, _, _, full_sources = _real_source_fixture()
        original = next(item for item in full_sources if item['role'] == 'asr_ja')
        raw = original_item('asr_zh')
        root = FIXTURE_ROOT
        auto_audio = Path(raw['copied_audio'])
        main_config = yaml.safe_load(Path('configs/dataset.yaml').read_text(encoding='utf-8'))
        # 固定CPU门禁不覆盖正式GPU配置；沿用新默认llama_runtime定位。
        defaults = {**main_config['auto_labeling'], 'device': 'cpu'}
        document = {'schema_version': 3, 'test_only': True,
        'preprocessing': {'vr_device': 'cpu'},
            'data_roots': {'full_label': (root / 'full_label').as_posix(),
                           'auto_vocal2midi2': (root / 'no_label').as_posix()},
            'auto_labeling': defaults,
            **{k: main_config[k] for k in ('dictionaries', 'global_phonemes', 'merged_phoneme_groups',
                                          'stage_label_modes', 'quality_tiers') if k in main_config},
            'datasets': [
                {'dataset_name': original['dataset_name'], 'label_mode': 'full_label',
                 'quality_tier': 'standard', 'stages': ['pretrain', 'finetune'],
                 'speaker': original['speaker'], 'language': original['language'],
                 'transcriptions': 'raw/transcriptions.csv', 'audio_dir': 'raw/wavs'},
                {'dataset_name': raw['dataset_name'], 'label_mode': 'auto_vocal2midi2',
                 'quality_tier': 'standard', 'stages': ['pretrain'],
                 'speaker': raw['speaker'], 'language': raw['language'], 'audio_dir': 'raw/wavs',
                 'test_prefixes': [auto_audio.stem],
                 'group': {'mode': 'regex', 'namespace': 'opencpop',
                           'pattern': r'^(?P<song>\d{4})\d{6}$', 'verified_song_identity': False}}]}
        path = root / 'datasets_dual.yaml'
        _write_if_changed(path, yaml.safe_dump(document, allow_unicode=True, sort_keys=False).encode('utf-8'))
        gate = _prepared_real_gate()
        from preprocessing.auto_label import model_preflight
        auto_producer = model_preflight(defaults, language=raw['language'])['source_sha256']
        out = GATE_ROOT.replace('/cache_', '/dual_cache_') + '_' + auto_producer[:8] + '_actual_asr'
        result = prepare_registered(_relative(path), stage='pretrain', output_dir=out, limit=2,
            analyzer=gate['analyzer'], rmvpe_extractor=gate['rmvpe'])
        manifest = load_manifest(result['manifest'])
        self.assertEqual(result['splits'], {'train': 1, 'valid': 1, 'test': 0})
        self.assertEqual({e['label_mode'] for e in manifest['items'].values()}, {'full_label', 'auto_vocal2midi2'})
        reader = FrozenFeatureReader(result['manifest'], require_core_support=False)
        for entry in reader.entries:
            arrays = reader.load_entry(entry)
            self.assertEqual(arrays['physical_targets'].shape[1], 32)
            self.assertEqual(arrays['macro_env'].shape[1], 12)
            if entry['label_mode'] == 'auto_vocal2midi2':
                self.assertEqual(entry['source_record']['group'], 'opencpop:2009')
                self.assertEqual(entry['source_record']['speaker'], 'opencpop')
                self.assertEqual(entry['source_record']['language'], 'zh')
            self.assertEqual(arrays['mel'].shape[1], 128)
            self.assertFalse(arrays['observation_mask'][:, 3:5].any())
            measured, voiced = gate['rmvpe'].extract(arrays['waveform'], 44100, len(arrays['f0']), 512, 44100)
            np.testing.assert_array_equal(arrays['f0'], measured)
            np.testing.assert_array_equal(arrays['voiced'], voiced)
        # 再次走正式auto入口，真实五阶段按SHA续跑；特征提取必须全部复用。
        with mock.patch.object(gate['analyzer'], 'observe', side_effect=AssertionError('resume ONNX rerun')):
            with mock.patch.object(gate['rmvpe'], 'extract', side_effect=AssertionError('resume RMVPE rerun')):
                resumed = prepare_registered(_relative(path), stage='pretrain', output_dir=out, limit=2,
                    analyzer=gate['analyzer'], rmvpe_extractor=gate['rmvpe'])
        self.assertEqual(resumed['generated'], 0)
        self.assertEqual(resumed['reused'], 2)
        auto_report = json.loads((PROJECT_ROOT / out / 'auto_labels/opencpop/report.json').read_bytes())
        self.assertTrue(auto_report['passed'])
        self.assertTrue(all(s['executed'] and s['reused_items'] > 0 for s in auto_report['stages'].values()))
        coverage = audit_supervision(result['manifest'])
        _atomic_write(PROJECT_ROOT / out / 'gate_report.json', (canonical_json({
            'schema_version': 3, 'status': 'passed', 'manifest': result['manifest'],
            'scope': gate['fixture']['scope'], 'fixture_mode': gate['fixture']['fixture_mode'],
            'input_scope': 'immutable_test_copies', 'input_copies_unchanged': True,
            'external_source_updates': verify_original_fixtures()['external_source_updates'],
            'pipeline_scope': 'formal_prepare_registered_true_full_and_auto_tracks_true_rmvpe_onnx_no_training',
            'config': _relative(path), 'auto_report': out + '/auto_labels/opencpop/report.json',
            'auto_binding': auto_report['binding'], 'reader_identity': FrozenFeatureReader(result['manifest'], require_core_support=False).identity,
            'original_full_audio': original, 'original_auto_audio': raw,
            'result': result, 'resume': resumed, 'rmvpe_bitwise_equal': True,
            'supervision_coverage': coverage}) + '\n').encode('utf-8'))

    def test_selected_onnx_rmvpe_configuration_is_actual_producer(self):
        from preprocessing.rmvpe import DEFAULT_ONNX
        config, tables, _, _ = _real_source_fixture()
        document = yaml.safe_load((PROJECT_ROOT / config).read_text(encoding='utf-8'))
        document['auto_labeling'] = {'rmvpe_model': DEFAULT_ONNX}
        file = PROJECT_ROOT / RAW_GATE / 'datasets_onnx.yaml'
        _write_if_changed(file, yaml.safe_dump(document, allow_unicode=True).encode('utf-8'))
        root = GATE_ROOT.replace('/cache_', '/onnx_cache_')
        result = prepare_registered(_relative(file), stage='pretrain', output_dir=root, tables=tables, limit=1,
            analyzer=self.analyzer)
        manifest = load_manifest(result['manifest'])
        self.assertEqual(manifest['binding']['models']['rmvpe']['model'], DEFAULT_ONNX)
        self.assertEqual(manifest['binding']['models']['rmvpe']['backend'], 'onnx')
        self.assertEqual(manifest['binding']['rmvpe_inference']['backend'], 'onnx')
        actual = RMVPEExtractor(DEFAULT_ONNX, backend='onnx')
        reader = FrozenFeatureReader(result['manifest'], require_core_support=False)
        arrays = reader[0]
        f0, voiced = actual.extract(arrays['waveform'], 44100, len(arrays['f0']), 512, 44100)
        np.testing.assert_array_equal(arrays['f0'], f0)
        np.testing.assert_array_equal(arrays['voiced'], voiced)

    def test_two_real_recordings_registered_dual_cache_rmvpe_and_resume(self):
        gate = _prepared_real_gate()
        result = gate['result']
        path = result['manifest']
        manifest = load_manifest(path)
        self.assertTrue(manifest['complete'])
        self.assertEqual(manifest['num_items'], 2)
        self.assertEqual(manifest['dataset_stage'], 'pretrain')
        self.assertEqual(result['splits'], {'train': 1, 'valid': 1, 'test': 0})
        self.assertEqual(manifest['tables'], gate['tables'])
        self.assertEqual({k: len(manifest['tables'][k]) for k in TABLE_NAMES},
                         {k: len(gate['tables'][k]) for k in TABLE_NAMES})
        self.assertEqual(manifest['vocab_size'], vocabulary_size(manifest['tables']['vocabulary']))
        # 正式词表策略以当前配置为准，新增全局事件音素也必须原样进入缓存。
        expected_globals = sorted(yaml.safe_load(Path('configs/dataset.yaml').read_text(
            encoding='utf-8'))['global_phonemes'])
        self.assertEqual(manifest['global_phonemes'], expected_globals)
        self.assertTrue(manifest['dictionary_sha256'])
        reader = FrozenFeatureReader(path, require_core_support=False)
        summaries = []
        for entry in reader.entries:
            arrays = reader.load_entry(entry)
            summary = validate_feature_arrays(arrays)
            wave = arrays['waveform']
            measured, voiced = gate['rmvpe'].extract(wave, 44100, len(arrays['f0']), 512, 44100)
            np.testing.assert_array_equal(arrays['f0'], measured)
            np.testing.assert_array_equal(arrays['voiced'], voiced)
            self.assertFalse(arrays['observation_mask'][:, 3:5].any())
            self.assertTrue(np.isnan(arrays['observations'][:, 3:5]).all())
            self.assertGreater(int(arrays['oral_mask'].sum()), 0)
            self.assertIn(entry['dataset_name'], {item['dataset_name'] for item in gate['origins']})
            self.assertEqual(entry['label_mode'], 'full_label')
            self.assertEqual(entry['stages'], ['pretrain', 'finetune'])
            self.assertEqual(entry['quality_tier'], 'standard')
            self.assertIsNotNone(entry['source_record']['source_identity'])
            summaries.append({'uid': entry['uid'], 'split': entry['split'], 'sha256': entry['sha256'],
                'num_frames': summary['num_frames'], 'num_tokens': summary['num_tokens'],
                'f0_supervised_frames': int(arrays['f0_mask'].sum()), 'voiced_frames': int(arrays['voiced'].sum()),
                'rmvpe_bitwise_equal': True, 'oral_supervised_by_axis': arrays['oral_mask'].sum(axis=0).tolist(),
                'onset_supervised_frames': int(arrays['onset_mask'].any(axis=1).sum())})
        with mock.patch.object(gate['analyzer'], 'observe', side_effect=AssertionError('resume must not rerun ONNX')):
            with mock.patch.object(gate['rmvpe'], 'extract', side_effect=AssertionError('resume must not rerun RMVPE')):
                resumed = prepare_registered(gate['config'], stage='pretrain', output_dir=GATE_ROOT,
                    tables=gate['tables'], limit=2, analyzer=gate['analyzer'], rmvpe_extractor=gate['rmvpe'])
        self.assertEqual(resumed['generated'], 0)
        self.assertEqual(resumed['reused'], 2)
        coverage = audit_supervision(path)
        try:
            require_supervision_support(coverage)
            core = {'passed': True}
        except ValueError as error:
            core = {'passed': False, 'reason': str(error), 'small_sample_only': True}
        verify_original_fixtures()
        report = {'schema_version': 3, 'date': '2026-12-09', 'status': 'passed',
            'scope': gate['fixture']['scope'], 'fixture_mode': gate['fixture']['fixture_mode'],
            'input_scope': 'immutable_test_copies', 'input_copies_unchanged': True,
            'external_source_updates': verify_original_fixtures()['external_source_updates'],
            'historical_source_metadata': gate['historical_source_metadata'],
            'origin_sha256': gate['fixture']['origin_sha256'],
            'pipeline_scope': 'explicit_original_audio_copies_under_artifacts_true_rmvpe_onnx_no_training',
            'manifest': path, 'reader_identity': FrozenFeatureReader(path, require_core_support=False).identity,
            'inputs_unchanged': True, 'input_file_identities': gate['inputs'], 'origins': gate['origins'],
            'items': summaries, 'resume': resumed, 'supervision_coverage': coverage, 'core_support_gate': core,
            'observation_dimensions': 119, 'supervised_dimensions': 117, 'untrained_indices': [3, 4],
            'storage': manifest['storage'], 'f0_source': 'RMVPE_PT_only',
            'tables': {k: len(manifest['tables'][k]) for k in TABLE_NAMES},
            'vocab_size': manifest['vocab_size'], 'global_phonemes': manifest['global_phonemes'],
            'merged_phoneme_groups': manifest['merged_phoneme_groups'],
            'dictionary_sha256': manifest['dictionary_sha256'],
            'anatomical_calibration': False, 'listening_acceptance': 'not_performed',
            'hf_glottal_modulation': 'training_proxy_no_claim_of_historical_metric_or_causality',
            'elapsed_seconds': round(gate['elapsed_seconds'], 3)}
        _atomic_write(PROJECT_ROOT / GATE_ROOT / 'gate_report.json', (canonical_json(report) + '\n').encode('utf-8'))
        _atomic_write(PROJECT_ROOT / GATE_ROOT / 'supervision_coverage.json', (canonical_json(coverage) + '\n').encode('utf-8'))


class TestV3PreprocessingTrainingIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_original_fixtures()
        cls.addClassCleanup(verify_original_fixtures)
        _prepared_real_gate()

    def test_primary_dataset_and_collator_accept_real_v3_samples(self):
        from training.v3_data import V3Dataset, collate_v3
        path = GATE_ROOT + '/manifest.json'
        train, valid = V3Dataset(path, split='train'), V3Dataset(path, split='valid')
        self.assertEqual(train.tables, _prepared_real_gate()['tables'])
        self.assertEqual(vocabulary_size(train.tables['vocabulary']), train.tables['vocab_size'])
        self.assertEqual(len(train.tables['speakers']), 2)
        batch = collate_v3([train[0], valid[0]])
        max_frames = max(train.lengths[0], valid.lengths[0])
        self.assertEqual(tuple(batch['state_target'].shape), (2, max_frames, 32))
        self.assertEqual(tuple(batch['macro_env'].shape), (2, max_frames, 12))
        self.assertEqual(tuple(batch['oral_polarity_weight'].shape), (2, max_frames, 4))
        # 短句 padding 位置不能凭硬编码旧录音长度决定，应按本轮冻结清单逐项检查。
        for row, frames in enumerate((train.lengths[0], valid.lengths[0])):
            self.assertFalse(batch['frame_mask'][row, frames:].any())
            self.assertFalse(batch['state_weight'][row, frames:].any())
        self.assertTrue(batch['state_target'].isfinite().all())
        self.assertTrue(batch['mel'].isfinite().all())

    def test_windows_spawn_dataloader_reads_frozen_entries(self):
        import torch
        from torch.utils.data import DataLoader
        from training.v3_data import V3Dataset, collate_v3
        data = V3Dataset(GATE_ROOT + '/manifest.json', split='train')
        # 先在父进程构造冻结 reader，再验证 Windows spawn 可以序列化该数据集。
        expected = data[0]
        loader = DataLoader(data, batch_size=1, num_workers=1, collate_fn=collate_v3,
            generator=torch.Generator().manual_seed(20261208))
        iterator = iter(loader)
        try:
            batch = next(iterator)
            torch.testing.assert_close(batch['state_target'][0], expected['state_target'])
            self.assertEqual(batch['uid'][0], expected['uid'])
        finally:
            iterator._shutdown_workers()



if __name__ == '__main__':
    unittest.main(verbosity=2)
