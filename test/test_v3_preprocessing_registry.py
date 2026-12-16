"""双轨注册、阶段隔离、完整ID继承和 RMVPE 唯一来源的回归门禁。

目录与短音频只用作明确的单元夹具，全部在 work；不充当生产语料，
不通过 mock 宣称自动标注或真实模型推理完成。真实录音门禁在 real 文件。
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
import yaml

from preprocessing.v3_contract import PROJECT_ROOT, canonical_json
from preprocessing.dataset_registry import scan_registry, select_registered, EmptyStageError, validate_sample_identity
from preprocessing.pipeline import prepare_registered, _split_groups, _retain_tables
from preprocessing.v3_cache import V3FeatureCache, FrozenFeatureReader, load_manifest
from preprocessing.v3_features import extract_features
from test.test_v3_preprocessing import fixture, fixture_arrays, TABLES


class TestV3PreprocessingRegistry(unittest.TestCase):
    def setUp(self):
        parent = PROJECT_ROOT / 'work/test_v3_preprocessing'
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='registry_', dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.full, self.no = self.root / 'full_label', self.root / 'no_label'
        self.full.mkdir(); self.no.mkdir()
        self.path = self.root / 'datasets.yaml'
        # 假音素只存在于显式 test_only 字典，不能为兼容夹具放宽生产词典门禁。
        dictionary = self.root / 'dictionary.txt'
        dictionary.write_text('a\ta\nb\tb\nq\tq\nz\tz\nunused\tunused\n', encoding='utf-8')
        self.config = {'schema_version': 3, 'test_only': True,
            'dictionaries': {'en': self.rel(dictionary), 'ja': self.rel(dictionary)},
            'data_roots': {'full_label': self.rel(self.full), 'auto_vocal2midi2': self.rel(self.no)}, 'datasets': []}
        self.save()

    @staticmethod
    def rel(path):
        return path.relative_to(PROJECT_ROOT).as_posix()

    def save(self):
        self.path.write_text(yaml.safe_dump(self.config, allow_unicode=True), encoding='utf-8')
        return self.rel(self.path)

    def corpus(self, name='target', mode='full_label', speaker='source_identity', stages=None, quality='high'):
        root = (self.full if mode == 'full_label' else self.no) / name
        (root / 'wavs').mkdir(parents=True)
        for item in ('train_a', 'valid_b'):
            sf.write(root / 'wavs' / (item + '.wav'), fixture()['waveform'], 44100, subtype='FLOAT')
        with (root / 'transcriptions.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['name', 'ph_seq', 'ph_dur', 'ph_num', 'note_seq', 'note_dur'])
            for item in ('train_a', 'valid_b'):
                writer.writerow([item, 'a b', '1.2 1.2', '2', 'A3', '2.4'])
        entry = {'dataset_name': name, 'label_mode': mode, 'stages': stages or ['pretrain', 'finetune'],
            'quality_tier': quality, 'speaker': speaker, 'language': 'en', 'test_prefixes': ['valid_']}
        self.config['datasets'].append(entry)
        self.save()
        return entry

    def test_track_defaults_and_stage_modes_select_both_then_full_only(self):
        """省略注册归属时，完整标签双阶段/标准质量，自动标签仅预训练/标准质量。"""
        full = self.corpus(name='labelled')
        auto = self.corpus(name='audio_only', mode='auto_vocal2midi2', stages=['pretrain'])
        for entry in (full, auto):
            entry.pop('stages')
            entry.pop('quality_tier')
        registry = scan_registry(self.save())
        self.assertEqual(registry['stage_label_modes'],
            {'pretrain': ['full_label', 'auto_vocal2midi2'], 'finetune': ['full_label']})
        self.assertEqual({r['label_mode'] for r in select_registered(registry, stage='pretrain')},
                         {'full_label', 'auto_vocal2midi2'})
        fine = select_registered(registry, stage='finetune')
        self.assertEqual([r['dataset_name'] for r in fine], ['labelled'])
        rows = {r['dataset_name']: r for r in registry['datasets']}
        self.assertEqual(rows['labelled']['stages'], ['pretrain', 'finetune'])
        self.assertEqual(rows['labelled']['quality_tier'], 'standard')
        self.assertEqual(rows['audio_only']['stages'], ['pretrain'])
        self.assertEqual(rows['audio_only']['quality_tier'], 'standard')

    def test_sidecar_defaults_follow_label_mode(self):
        for mode, root in (('full_label', self.full), ('auto_vocal2midi2', self.no)):
            with self.subTest(mode=mode):
                child = root / mode
                child.mkdir()
                (child / 'dataset.yaml').write_text(yaml.safe_dump({
                    'dataset_name': mode, 'label_mode': mode, 'speaker': 'explicit', 'language': 'ja'}),
                    encoding='utf-8')
        registry = scan_registry(self.save())
        self.assertEqual(len(select_registered(registry, stage='pretrain')), 2)
        self.assertEqual([r['dataset_name'] for r in select_registered(registry, stage='finetune')], ['full_label'])

    def test_stage_modes_are_validated_and_bound_into_registry_hash(self):
        self.corpus(stages=['pretrain'])
        first = scan_registry(self.save())
        self.config['stage_label_modes'] = {'pretrain': ['full_label'], 'finetune': ['full_label']}
        second = scan_registry(self.save())
        self.assertNotEqual(first['registry_sha256'], second['registry_sha256'])
        self.assertEqual(second['stage_label_modes']['pretrain'], ['full_label'])
        invalid = [None, {}, {'pretrain': ['full_label']},
            {'pretrain': [], 'finetune': ['full_label']},
            {'pretrain': ['full_label', 'full_label'], 'finetune': ['full_label']},
            {'pretrain': ['unknown'], 'finetune': ['full_label']},
            {'pretrain': [['full_label']], 'finetune': ['full_label']},
            {'pretrain': ['full_label'], 'finetune': ['auto_vocal2midi2']},
            {'pretrain': ['full_label'], 'finetune': ['full_label', 'auto_vocal2midi2']}]
        for modes in invalid:
            with self.subTest(modes=modes):
                self.config['stage_label_modes'] = modes
                with self.assertRaisesRegex(ValueError, 'stage_label_modes'):
                    scan_registry(self.save())

    def test_formal_stage_modes_and_declared_full_registrations(self):
        from preprocessing.dataset_registry import _read_config, _registration_entry
        document, _ = _read_config('configs/dataset.yaml')
        self.assertEqual(document['stage_label_modes'],
            {'pretrain': ['full_label', 'auto_vocal2midi2'], 'finetune': ['full_label']})
        resolved = [_registration_entry(r, document.get('registration_templates', {}), document['data_roots'])
                    for r in document['datasets']]
        full = [r for r in resolved if r['label_mode'] == 'full_label']
        # 登记数量随用户新增语料变化；仍逐项核验当前声明没有被丢弃、重复或
        # 混为无标签轨，并继续检查正式阶段与质量规则，不能只把19换成新常数。
        declared_full = [r for r in document['datasets'] if r['label_mode'] == 'full_label']
        self.assertEqual(len(full), len(declared_full))
        # 发布模板为空时仍用独立示例核验完整标注默认许可，不能把空表当作已注册。
        probe = _registration_entry({'raw_data_dir': 'data/full_label/Example/raw',
            'label_mode': 'full_label', 'speaker': 'voice', 'language': 'zh'}, {}, document['data_roots'])
        self.assertEqual((probe['stages'], probe['quality_tier']), (['pretrain', 'finetune'], 'standard'))
        # 同一数据集可按语种/歌手分多条注册，唯一性使用正式注册名而非目录名。
        self.assertEqual(len({r.get('name', r['dataset_name']) for r in full}), len(full))
        self.assertEqual([(r['speaker'], r['language'], r.get('spk_id')) for r in full],
            [(r['speaker'], r['language'], r.get('spk_id')) for r in declared_full])
        for raw, row in zip(declared_full, full, strict=True):
            self.assertEqual(row['stages'], raw.get('stages', ['pretrain', 'finetune']))
            self.assertEqual(row['quality_tier'], raw.get('quality_tier', 'standard'))
        # 用真实空 data 根校验正式策略，禁止通过 test_only 绕过固定轨道顺序。
        self.config.pop('test_only')
        self.config['data_roots'] = {'full_label': 'data/full_label', 'auto_vocal2midi2': 'data/no_label'}
        for modes in ({'pretrain': ['full_label'], 'finetune': ['full_label']},
                      {'pretrain': ['auto_vocal2midi2', 'full_label'], 'finetune': ['full_label']}):
            self.config['stage_label_modes'] = modes
            with self.subTest(modes=modes), self.assertRaisesRegex(ValueError, 'stage_label_modes'):
                scan_registry(self.save())

    def test_auto_is_rejected_before_selection_including_absent_and_sidecar(self):
        from preprocessing.dataset_registry import _read_config
        identity = {'dataset_name': 'unlabelled', 'label_mode': 'auto_vocal2midi2',
                    'stages': ['pretrain', 'finetune'], 'quality_tier': 'high',
                    'speaker': 'explicit', 'language': 'ja'}
        with self.assertRaisesRegex(ValueError, 'full_label'):
            validate_sample_identity(identity)
        self.config['datasets'] = [identity]
        with self.assertRaisesRegex(ValueError, 'full_label'):
            _read_config(self.save())
        self.config['datasets'] = []
        child = self.no / 'unlabelled'
        child.mkdir()
        (child / 'dataset.yaml').write_text(yaml.safe_dump(identity), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'full_label'):
            scan_registry(self.save())

    def test_selection_enforces_modes_in_addition_to_quality_and_stages(self):
        self.corpus(name='audio_only', mode='auto_vocal2midi2', stages=['pretrain'], quality='high')
        self.config['stage_label_modes'] = {'pretrain': ['full_label'], 'finetune': ['full_label']}
        registry = scan_registry(self.save())
        with self.assertRaises(EmptyStageError):
            select_registered(registry, stage='pretrain')

    def test_inline_languages_use_the_declared_phone_dictionary(self):
        # 不依赖外部模型，实际读入 CSV 并走正式的语种、音素字典和对齐流程。
        root = self.full / 'mixed'
        (root / 'wavs').mkdir(parents=True)
        sf.write(root / 'wavs/line.wav', np.zeros(44100, np.float32), 44100)
        japanese = self.root / 'ja.txt'
        japanese.write_text('ka\tka\n', encoding='utf-8')
        self.config['dictionaries']['ja'] = self.rel(japanese)
        self.config['datasets'] = [dict(dataset_name='mixed', label_mode='full_label',
            speaker='voice', language='en')]
        def prepare_line(phone):
            with (root / 'transcriptions.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['name', 'ph_seq', 'ph_dur', 'ph_num', 'note_seq', 'note_dur'])
                writer.writerow(['line', f'a {phone}', '0.5 0.5', '2', 'A3', '1.0'])
            with mock.patch('preprocessing.pipeline.prepare_cache', return_value={'schema_version': 3}) as prepare:
                prepare_registered(self.save(), stage='pretrain', output_dir=self.rel(self.root / 'out'))
                return prepare.call_args
        for phone in ('ja/ka', 'ja:ka'):
            with self.subTest(phone=phone):
                call = prepare_line(phone)
                align = call.args[0][0]['alignment']
                tables = call.kwargs['tables']
                self.assertEqual(int(align['language_id']), tables['languages']['en'])
                self.assertEqual(align['tokens'].tolist(),
                    [tables['vocabulary'][key] for key in ('en:a', 'ja:ka')])
        for phone in ('ja/a', 'xx/ka', 'ja/SP', 'ka'):
            with self.subTest(phone=phone), self.assertRaises(ValueError):
                prepare_line(phone)

    def test_prelabeled_no_label_does_not_require_tifa_dictionaries(self):
        # 模拟用户只安装训练侧依赖的情形。自带标注仍属于 no_label，不能流入精调。
        root = self.no / 'singer/raw'
        (root / 'wavs').mkdir(parents=True)
        sf.write(root / 'wavs/line.wav', np.zeros(44100, np.float32), 44100)
        (root / 'transcriptions.csv').write_text(
            'name,ph_seq,ph_dur,ph_num,note_seq,note_dur\nline,a,1.0,1,A3,1.0\n', encoding='utf-8')
        self.config['datasets'] = [dict(raw_data_dir=self.rel(root), label_mode='no_label',
            speaker='singer', language='en')]
        self.config['auto_labeling'] = {'tifa_model_dir': 'checkpoints/vocal2midi2/missing_tifa_test'}
        with mock.patch('preprocessing.pipeline.prepare_cache', return_value={'schema_version': 3}) as prepare:
            prepare_registered(self.save(), stage='pretrain', output_dir=self.rel(self.root / 'out'),
                auto_labeler=mock.Mock(side_effect=AssertionError('已有标注不得启动自动标注')))
        record = prepare.call_args.args[0][0]
        self.assertEqual((record['label_mode'], record['stages']), ('auto_vocal2midi2', ['pretrain']))
        self.assertEqual(record['source_record']['source_csv'], self.rel(root / 'transcriptions.csv'))
        # 仅剩音频就必须恢复对自动标注依赖的严格检查。
        (root / 'transcriptions.csv').unlink()
        with self.assertRaisesRegex(ValueError, '词典'):
            scan_registry(self.save())

    def test_empty_roots_report_zero_and_stage_blocked(self):
        report = scan_registry(self.save())
        self.assertEqual(report['counts_by_mode'], {'full_label': 0, 'auto_vocal2midi2': 0})
        with self.assertRaises(EmptyStageError) as error:
            select_registered(report, stage='pretrain')
        self.assertEqual(error.exception.report['selected_count'], 0)
        with mock.patch('preprocessing.pipeline.prepare_cache', side_effect=AssertionError('must not analyze')):
            with self.assertRaises(EmptyStageError):
                prepare_registered(self.rel(self.path), stage='pretrain', output_dir=self.rel(self.root / 'cache'))

    def test_directory_name_does_not_guess_person_or_language(self):
        (self.no / 'someone_zh').mkdir()
        report = scan_registry(self.save())
        self.assertEqual(report['discovered'][0]['dataset_name'], 'someone_zh')
        self.assertEqual(report['registered_count'], 0)
        self.assertEqual(len(report['pending_registration']), 1)
        with self.assertRaises(EmptyStageError):
            select_registered(report, stage='pretrain')

    def test_explicit_metadata_and_stages_preserved(self):
        self.corpus()
        report = scan_registry(self.save())
        source = select_registered(report, stage='finetune')[0]
        self.assertEqual(source['speaker'], 'source_identity')
        self.assertEqual(source['stages'], ['pretrain', 'finetune'])
        self.assertEqual(source['label_mode'], 'full_label')
        self.assertEqual(source['quality_tier'], 'high')

    def test_quality_tier_cannot_enable_low_quality_finetune(self):
        self.corpus(quality='standard')
        registry = scan_registry(self.save())
        self.assertEqual(len(select_registered(registry, stage='finetune')), 1)
        self.config['datasets'].clear()
        self.corpus(name='low_corpus', quality='low')
        with self.assertRaisesRegex(ValueError, 'low'):
            scan_registry(self.save())

    def test_stage_filter_does_not_fallback(self):
        self.corpus(stages=['pretrain'], quality='standard')
        report = scan_registry(self.save())
        self.assertEqual(len(select_registered(report, stage='pretrain')), 1)
        with self.assertRaises(EmptyStageError):
            select_registered(report, stage='finetune')
        with self.assertRaises(ValueError):
            select_registered(report, stage='pretrain', dataset_names=['missing'])

    def test_unregistered_template_never_activates_old_source(self):
        (self.full / 'matched_name').mkdir()
        self.config['registration_templates'] = {'matched_name': {'speaker': 'historic_source', 'language': 'ja'}}
        report = scan_registry(self.save())
        self.assertEqual(report['registered_count'], 0)
        self.config['datasets'] = [{'dataset_name': 'matched_name', 'metadata_template': 'matched_name',
            'label_mode': 'full_label', 'stages': ['pretrain'], 'quality_tier': 'standard'}]
        source = scan_registry(self.save())['datasets'][0]
        self.assertEqual(source['speaker'], 'historic_source')
        self.assertEqual(source['language'], 'ja')

    def test_sidecar_is_explicit_registration(self):
        root = self.no / 'new_corpus'; root.mkdir()
        metadata = {'dataset_name': 'new_corpus', 'label_mode': 'auto_vocal2midi2',
            'stages': ['pretrain'], 'quality_tier': 'standard', 'speaker': 'declared', 'language': 'ja'}
        (root / 'dataset.yaml').write_text(yaml.safe_dump(metadata), encoding='utf-8')
        report = scan_registry(self.save())
        self.assertEqual(report['registered_count'], 1)
        self.assertEqual(len(report['metadata_sha256']), 1)

    def test_formal_roots_cannot_default_or_redirect_to_v2(self):
        self.config.pop('test_only')
        self.config['data_roots']['full_label'] = '../v2/data/test_v2'
        with self.assertRaisesRegex(ValueError, 'data/full_label'):
            scan_registry(self.save())

    def test_sample_metadata_requires_all_fields_and_explicit_stage(self):
        with self.assertRaises(ValueError):
            validate_sample_identity({'dataset_name': 'x'})
        with self.assertRaises(ValueError):
            validate_sample_identity({'dataset_name': 'x', 'label_mode': 'full_label',
                'quality_tier': 'standard', 'stages': ['pretrain']}, dataset_stage='finetune')

    def test_finetune_cannot_rebuild_subset_tables(self):
        self.corpus()
        with self.assertRaisesRegex(ValueError, '完整.*tables'):
            prepare_registered(self.rel(self.path), stage='finetune', output_dir=self.rel(self.root / 'cache'))

    def test_full_tables_keep_unused_rows_append_speaker_and_reject_oov(self):
        from copy import deepcopy
        original = {'vocabulary': {'<pad>': 0, 'en:a': 1, 'en:b': 2, 'ja:unused': 3, 'AP': 4, 'SP': 5},
            'speakers': {'old_first': 0, 'old_unused': 1}, 'languages': {'ja': 0, 'en': 1}}
        record = {'language': 'en', 'singer': 'new_voice', 'metadata': {'phone_events': [{'label': 'a', 'duration': 1}]}}
        kept, audit = _retain_tables([record], original)
        self.assertEqual(kept['vocabulary'], original['vocabulary'])
        self.assertEqual(kept['languages'], original['languages'])
        self.assertEqual(kept['speakers'], {'old_first': 0, 'old_unused': 1, 'new_voice': 2})
        self.assertEqual(audit['retained_speaker_rows'], original['speakers'])
        bad = deepcopy(record); bad['metadata']['phone_events'][0]['label'] = 'oov'
        with self.assertRaisesRegex(ValueError, 'OOV'):
            _retain_tables([bad], original)
        bad = deepcopy(record); bad['language'] = 'zh'
        with self.assertRaisesRegex(ValueError, 'OOV'):
            _retain_tables([bad], original)

    def test_finetune_tables_dir_uses_pretrain_complete_tables_and_split(self):
        self.corpus(speaker='new_voice')
        master = {'vocabulary': {'<pad>': 0, 'en:a': 1, 'en:b': 2, 'en:unused': 3, 'AP': 4, 'SP': 5},
            'speakers': {'old_voice': 0, 'unused_voice': 1}, 'languages': {'en': 0, 'ja': 1}}
        master['dictionary_sha256'] = scan_registry(self.save())['phoneme_policy']['dictionary_sha256']
        split_policy = {'seed': 20261208, 'validation_fraction': .1,
            'group_assignments': {'new_voice:train_a': 'train', 'new_voice:valid_b': 'valid'}}
        parent = self.root / 'pretrain'
        cache = V3FeatureCache(self.rel(parent), dataset_stage='pretrain', tables=master,
            binding={'test_only': True, 'registry': {'split_policy': split_policy}})
        cache.put('parent', fixture_arrays(), input_sha256='1' * 64)
        cache.mark_complete(['parent'])
        with mock.patch('preprocessing.pipeline.prepare_cache', return_value={'schema_version': 3}) as prepare:
            prepare_registered(self.rel(self.path), stage='finetune', tables_dir=self.rel(parent),
                output_dir=self.rel(self.root / 'finetune'), limit=1)
        kwargs = prepare.call_args.kwargs
        self.assertEqual(kwargs['tables']['vocabulary'], master['vocabulary'])
        self.assertEqual(kwargs['tables']['languages'], master['languages'])
        self.assertEqual(kwargs['tables']['speakers'], {'old_voice': 0, 'unused_voice': 1, 'new_voice': 2})
        self.assertEqual(kwargs['dataset_stage'], 'finetune')
        self.assertEqual(prepare.call_args.args[0][0]['stages'], ['pretrain', 'finetune'])
        self.assertEqual(kwargs['registry_binding']['table_extension']['appended_speaker_rows'], {'new_voice': 2})

    def test_shared_phoneme_metadata_survives_real_tables_dir_pipeline(self):
        from basics.phonemes import build_vocabulary, phoneme_metadata, PHONEME_METADATA_FIELDS
        self.corpus(speaker='new_voice')
        self.config['merged_phoneme_groups'] = [['en/a', 'ja:a']]
        policy = scan_registry(self.save())['phoneme_policy']
        vocabulary = build_vocabulary(policy['phonemes_by_language'], policy['global_phonemes'], policy['merged_phoneme_groups'])
        master = {'vocabulary': vocabulary, 'speakers': {'old_voice': 0, 'unused_voice': 1},
            'languages': {'en': 0, 'ja': 1}, **phoneme_metadata(vocabulary, policy['global_phonemes'],
                policy['merged_phoneme_groups'], policy['dictionary_sha256'])}
        split = {'seed': 20261208, 'validation_fraction': .1,
                 'group_assignments': {'new_voice:train_a': 'train', 'new_voice:valid_b': 'valid'}}
        parent = self.root / 'shared_pretrain'
        cache = V3FeatureCache(self.rel(parent), dataset_stage='pretrain', tables=master,
            binding={'test_only': True, 'registry': {'split_policy': split, 'phoneme_policy': policy}})
        cache.put('parent', fixture_arrays(), input_sha256='2' * 64)
        cache.mark_complete(['parent'])
        with mock.patch('preprocessing.pipeline.prepare_cache', return_value={'schema_version': 3}) as prepare:
            prepare_registered(self.rel(self.path), stage='finetune', tables_dir=self.rel(parent),
                output_dir=self.rel(self.root / 'shared_finetune'), limit=1)
        inherited = prepare.call_args.kwargs['tables']
        self.assertEqual(inherited['vocabulary'], master['vocabulary'])
        self.assertEqual(inherited['vocabulary']['en:a'], inherited['vocabulary']['ja:a'])
        self.assertLess(inherited['vocab_size'], len(inherited['vocabulary']))
        for key in PHONEME_METADATA_FIELDS:
            self.assertEqual(inherited[key], master[key])
        self.assertEqual(inherited['speakers'], {'old_voice': 0, 'unused_voice': 1, 'new_voice': 2})
        self.assertEqual(inherited['languages'], master['languages'])
        self.assertEqual(prepare.call_args.args[0][0]['alignment']['tokens'].tolist(),
            [vocabulary['en:a'], vocabulary['en:b']])

    def test_stage_subset_never_rebalances_song_splits(self):
        records = [{'group': f'song:{i}', 'registry_name': 'd', 'metadata': {'source_name': str(i)}} for i in range(50)]
        source = [{'name': 'd', 'test_prefixes': []}]
        all_splits = _split_groups(records, source, validation_fraction=.1, seed=4)
        selected = _split_groups(records[5:9], source, validation_fraction=.1, seed=4)
        self.assertEqual(selected, {r['group']: all_splits[r['group']] for r in records[5:9]})
        inherited = _split_groups(records[5:9], source, validation_fraction=.1, seed=4,
            parent_policy={'seed': 4, 'validation_fraction': .1, 'group_assignments': all_splits})
        self.assertEqual(inherited, selected)

    def _mock_auto_report(self, dataset, options, output_dir):
        """真实报告结构的明确单元夹具；test_only不能冒充ASR/TiFA/GAME实测。"""
        target = PROJECT_ROOT / output_dir
        (target / 'wavs').mkdir(parents=True)
        raw = PROJECT_ROOT / dataset['raw_data_dir']
        rows, csv_rows, raw_recordings, files = [], [], [], {}
        for name in ('train_a', 'valid_b'):
            source_audio = self.rel(raw / 'wavs' / (name + '.wav'))
            audio = self.rel(target / 'wavs' / (name + '.wav'))
            (PROJECT_ROOT / audio).write_bytes((PROJECT_ROOT / source_audio).read_bytes())
            digest = hashlib.sha256((PROJECT_ROOT / source_audio).read_bytes()).hexdigest()
            raw_recordings.append({'path': source_audio, 'sha256': digest,
                'speaker': 'source_identity', 'language': 'en', 'group': 'source_identity:' + name})
            row = {'name': name, 'ph_seq': 'a b', 'ph_dur': '1.2 1.2', 'ph_num': '2',
                'note_seq': 'A3', 'note_dur': '2.4', 'speaker': 'source_identity', 'language': 'en',
                'source_audio': source_audio}
            csv_rows.append(row)
            rows.append({'schema_version': 3, 'binding': 'f' * 64, 'dataset_name': dataset['dataset_name'],
                'label_mode': dataset['label_mode'], 'quality_tier': dataset['quality_tier'], 'stages': dataset['stages'],
                'csv': row, 'source_audio': source_audio, 'source_audio_sha256': digest,
                'singer': 'source_identity', 'language': 'en', 'group': 'source_identity:' + name, 'source_start_sample': 0,
                'source_end_sample': 105840, 'source_offset_s': 0., 'duration': 2.4, 'audio_sha256': digest,
                'confidence': {'asr': .9, 'tifa': .9},
                'phone_events': [{'start': 0., 'end': 1.2}, {'start': 1.2, 'end': 2.4}],
                'note_events': [{'start': 0., 'end': 2.4}]})
            files[audio] = digest
        csv_path = target / 'transcriptions.csv'
        with csv_path.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0])); writer.writeheader(); writer.writerows(csv_rows)
        jsonl = target / 'transcriptions.jsonl'
        jsonl.write_text(''.join(canonical_json(r) + '\n' for r in rows), encoding='utf-8')
        for path in (csv_path, jsonl):
            files[self.rel(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return {'schema_version': 3, 'test_only': True, 'binding': 'f' * 64, 'passed': True,
            'accepted_count': 2, 'rejected_count': 0, 'csv_rows': 2, 'jsonl_rows': 2, 'errors': [],
            'partial_run': False, 'completed_through': 'word_note_alignment', 'real_model_inference': True,
            'csv_path': self.rel(csv_path), 'jsonl_path': self.rel(jsonl), 'source_files': {}, 'model_files': {},
            'output_files': files, 'raw_recordings': raw_recordings,
            'prepared_dataset': {'raw_data_dir': output_dir, 'transcriptions': 'transcriptions.csv', 'audio_dir': 'wavs',
                'speaker': {'mode': 'column', 'column': 'speaker'}, 'language': {'mode': 'column', 'column': 'language'}}}

    def test_auto_workspace_for_default_binary_cache(self):
        """真实标注器只能写 work。正式缓存和自定义子目录下的断点必须互相隔离。"""
        from preprocessing.pipeline import _auto_label_target
        from preprocessing.auto_label_contract import relative_path
        targets = [_auto_label_target(cache, '未标注') for cache in (
            'data/binary/pretrain', 'data/binary/pretrain/extra', 'work/old')]
        self.assertEqual(len(set(targets)), 3)
        for target in targets:
            self.assertTrue(relative_path(target, output=True).is_relative_to('work'))
        self.assertEqual(targets[-1], 'work/old/auto_labels/未标注')
        with self.assertRaises(ValueError):
            _auto_label_target('data/binary/pretrain', '../other')

    def test_auto_csv_uses_same_records_cache_api_and_keeps_original_groups(self):
        self.corpus(name='audio_only', mode='auto_vocal2midi2', stages=['pretrain'], quality='standard')
        with mock.patch('preprocessing.pipeline.prepare_cache', return_value={'schema_version': 3}) as prepare:
            prepare_registered(self.rel(self.path), stage='pretrain', output_dir=self.rel(self.root / 'cache'),
                auto_labeler=self._mock_auto_report)
        records = prepare.call_args.args[0]
        self.assertEqual({r['label_mode'] for r in records}, {'auto_vocal2midi2'})
        self.assertEqual({r['source_record']['group'] for r in records}, {'source_identity:train_a', 'source_identity:valid_b'})
        self.assertEqual({r['split'] for r in records}, {'train', 'valid'})
        self.assertTrue(all(r['source_record']['auto_label_binding_sha256'] == 'f' * 64 for r in records))
        self.assertTrue(all(r['source_record']['auto_origin']['source_audio_sha256'] for r in records))

    def test_new_auto_topology_and_whole_recording_loudness_survive_csv_adapter(self):
        self.corpus(name='audio_only', mode='auto_vocal2midi2', stages=['pretrain'], quality='standard')
        def label(dataset, options, output_dir):
            report=self._mock_auto_report(dataset, options, output_dir)
            path=PROJECT_ROOT/report['jsonl_path']
            rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            for row in rows:
                row.update(uid=row['csv']['name'], prev_uid=None, source_start_s=0., source_end_s=2.4,
                    measured_lufs=-25., applied_gain_db=6., true_peak_dbfs_before=-12., true_peak_dbfs_after=-6.)
            path.write_text(''.join(canonical_json(row)+'\n' for row in rows),encoding='utf-8')
            report['output_files'][report['jsonl_path']]=hashlib.sha256(path.read_bytes()).hexdigest()
            return report
        with mock.patch('preprocessing.pipeline.prepare_cache',return_value={'schema_version':3}) as prepared:
            prepare_registered(self.save(),stage='pretrain',output_dir=self.rel(self.root/'cache'),auto_labeler=label)
        for record in prepared.call_args.args[0]:
            origin=record['source_record']['auto_origin']
            self.assertIn('prev_uid',origin)
            self.assertEqual(origin['applied_gain_db'],6.)
            self.assertEqual(origin['source_end_s'],2.4)
            self.assertIn('uid',origin)

    def test_auto_missing_origin_report_cannot_publish_cache(self):
        self.corpus(name='audio_only', mode='auto_vocal2midi2', stages=['pretrain'], quality='standard')
        def label(dataset, options, output_dir):
            report = self._mock_auto_report(dataset, options, output_dir)
            report['raw_recordings'] = []
            return report
        with mock.patch('preprocessing.pipeline.prepare_cache', side_effect=AssertionError('must not publish')):
            with self.assertRaisesRegex(ValueError, '原录音'):
                prepare_registered(self.rel(self.path), stage='pretrain', output_dir=self.rel(self.root / 'cache'), auto_labeler=label)

    def test_auto_group_in_jsonl_must_match_original_registration(self):
        self.corpus(name='audio_only', mode='auto_vocal2midi2', stages=['pretrain'], quality='standard')
        from preprocessing.pipeline import _standardize_auto_result
        source = scan_registry(self.save())['datasets'][0]
        out = self.rel(self.root / 'auto')
        report = self._mock_auto_report({**source, 'raw_data_dir': source['root']}, {}, out)
        path = PROJECT_ROOT / report['jsonl_path']
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        rows[0]['group'] = 'wrong_content_hash_group'
        path.write_text(''.join(canonical_json(r) + '\n' for r in rows), encoding='utf-8')
        report['output_files'][report['jsonl_path']] = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, '歌组'):
            _standardize_auto_result(report, source, out)

    def test_auto_resume_ignores_timing_but_binds_outputs_and_models(self):
        self.corpus(name='audio_only', mode='auto_vocal2midi2', stages=['pretrain'], quality='standard')
        from preprocessing.pipeline import _standardize_auto_result
        source = scan_registry(self.save())['datasets'][0]
        out = self.rel(self.root / 'auto')
        report = self._mock_auto_report({**source, 'raw_data_dir': source['root']}, {}, out)
        _, first, _ = _standardize_auto_result(report, source, out)
        report['seconds'] = 999
        report['stages'] = {'asr': {'executed_this_run': False, 'reused_items': 2}}
        _, second, _ = _standardize_auto_result(report, source, out)
        self.assertEqual(first, second)
        target = PROJECT_ROOT / report['csv_path']
        target.write_bytes(target.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'SHA'):
            _standardize_auto_result(report, source, out)

    def test_auto_partial_real_stage_never_enters_feature_cache(self):
        self.corpus(name='audio_only', mode='auto_vocal2midi2', stages=['pretrain'], quality='standard')
        from preprocessing.pipeline import AutoLabelPreparationError
        with mock.patch('preprocessing.pipeline.prepare_cache', side_effect=AssertionError('must not publish')):
            with self.assertRaises(AutoLabelPreparationError):
                prepare_registered(self.rel(self.path), stage='pretrain', output_dir=self.rel(self.root / 'cache'),
                    auto_labeler=lambda *args: {'partial_run': True, 'errors': [{'reason': 'missing_runtime'}]})

    def test_nondefault_rmvpe_path_is_never_silently_ignored(self):
        self.corpus(stages=['pretrain'])
        self.config['auto_labeling'] = {'rmvpe_model': 'checkpoints/analyzer/pitch.onnx'}
        with mock.patch('preprocessing.pipeline.prepare_cache', side_effect=AssertionError('must reject invalid path')):
            with self.assertRaisesRegex(ValueError, 'rmvpe_model'):
                prepare_registered(self.save(), stage='pretrain', output_dir=self.rel(self.root / 'cache'))

    def test_verified_onnx_selection_is_forwarded_to_cache(self):
        from preprocessing.rmvpe import DEFAULT_ONNX
        self.corpus(stages=['pretrain'])
        self.config['auto_labeling'] = {'rmvpe_model': DEFAULT_ONNX}
        with mock.patch('preprocessing.pipeline.prepare_cache', return_value={'schema_version': 3}) as prepare:
            prepare_registered(self.save(), stage='pretrain', output_dir=self.rel(self.root / 'cache'))
        self.assertEqual(prepare.call_args.kwargs['rmvpe_model_path'], DEFAULT_ONNX)

    def test_default_auto_options_match_agent_defaults_and_all_paths_relative(self):
        from preprocessing.auto_label import DEFAULTS, BUNDLES, normalize_options
        document = yaml.safe_load((PROJECT_ROOT / 'configs/dataset.yaml').read_text(encoding='utf-8'))
        options = normalize_options(document['auto_labeling'])
        for key, value in DEFAULTS.items():
            if key == 'device':
                self.assertEqual(options[key], 'gpu')
            else:
                self.assertEqual(options[key], value)
        for key in (*BUNDLES, 'llama_runtime_dir', 'rmvpe_model'):
            self.assertFalse(Path(options[key]).is_absolute())
        self.assertEqual(options['llama_runtime_dir'], 'checkpoints/vocal2midi2/llama_runtime')

    def test_frozen_reader_detects_dual_data_change(self):
        cache = V3FeatureCache(self.rel(self.root / 'cache'), dataset_stage='pretrain', tables=TABLES, binding={'test_only': True})
        cache.put('a', fixture_arrays(), input_sha256='0' * 64)
        cache.mark_complete(['a'])
        reader = FrozenFeatureReader(self.rel(cache.path), fixture_binding=cache.binding)
        with cache.data_paths['analysis'].open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'data.*变化'):
            reader[0]


class TestV3PreprocessingRMVPESource(unittest.TestCase):
    def test_missing_rmvpe_never_falls_back_to_onnx_pitch(self):
        f = fixture(); f.pop('rmvpe')
        with self.assertRaisesRegex(ValueError, 'RMVPE'):
            extract_features(**f)

    def test_poisoned_analyzer_pitch_f0_has_no_effect_on_f0_or_voiced(self):
        f = fixture(); first = extract_features(**f)
        f['pitch']['f0_hz'][:] = np.nan
        f['pitch']['log2_f0_hz'][:] = np.inf
        f['observations'][:, 0] = 16
        second = extract_features(**f)
        for key in ('f0', 'voiced', 'f0_mask', 'base_cents', 'transition_cents', 'vibrato_cents'):
            np.testing.assert_array_equal(first[key], second[key])

    def test_invalid_onnx_gate_cannot_override_rmvpe_f0_voiced(self):
        f = fixture(); first = extract_features(**f)
        f['pitch']['valid_frames'][:] = False
        f['pitch']['voicing_probability'][:] = 0
        second = extract_features(**f)
        for key in ('f0', 'voiced', 'f0_mask', 'voiced_mask', 'f0_weight'):
            np.testing.assert_array_equal(first[key], second[key])
        self.assertFalse(second['oral_mask'].any())

    def test_rmvpe_unvoiced_masks_f0_even_when_onnx_is_confident(self):
        f = fixture()
        f['rmvpe']['voiced'][:] = False
        f['rmvpe']['f0_hz'][:] = 0
        arrays = extract_features(**f)
        self.assertFalse(arrays['voiced'].any())
        self.assertFalse(arrays['f0_mask'].any())
        self.assertTrue(arrays['voiced_mask'].all())
        self.assertFalse(arrays['f0'].any())

    def test_target_aligned_rmvpe_result_is_preserved_bitwise(self):
        f = fixture(); frames = len(f['alignment']['frame_mask'])
        f['rmvpe'] = {'f0_hz': np.linspace(220, 240, frames, dtype=np.float32),
            'voiced': np.ones(frames, bool), 'valid_frames': np.ones(frames, bool),
            'frame_times_s': np.arange(frames) * 512 / 44100}
        actual = extract_features(**f)
        np.testing.assert_array_equal(actual['f0'], f['rmvpe']['f0_hz'])
        np.testing.assert_array_equal(actual['voiced'], f['rmvpe']['voiced'])

if __name__ == '__main__':
    unittest.main(verbosity=2)
