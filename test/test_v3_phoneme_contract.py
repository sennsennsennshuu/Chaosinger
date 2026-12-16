"""E节统一音素契约的生产入口回归；夹具全部显式位于本机 artifacts。

覆盖真实 TSV、全局符号、并查集传递闭包、多对一稠密 ID、三表闭合、跨阶段
继承及词典/源码身份失效。合成小数组仅用于事务测试，不冒称真实语音模型验收。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

from basics.phonemes import (DEFAULT_GLOBAL_PHONEMES, DEFAULT_DICTIONARIES,
    TABLE_NAMES, PHONEME_METADATA_FIELDS, build_vocabulary, vocabulary_size,
    validate_vocabulary, resolve_phoneme_key, normalize_phoneme_key,
    normalize_merged_phoneme_groups, normalize_phoneme_policy,
    load_dictionary_phonemes, phoneme_metadata)
from preprocessing.dataset_registry import scan_registry
from preprocessing.v3_cache import (V3FeatureCache, FrozenFeatureReader,
    validate_tables, read_tables_directory, _read_manifest_file, producer_binding)
from preprocessing.pipeline import _read_parent_tables, _retain_tables
from preprocessing.v3_features import alignment_from_events
from preprocessing.auto_label import validate_target_vocabulary, validate_target_phone_events
from test.test_v3_preprocessing import fixture_arrays


class TestV3PhonemeCore(unittest.TestCase):
    def setUp(self):
        self.inventory = {'zh': ['a', 'i', 'm'], 'ja': ['a', 'i', 'm'],
                          'en': ['aa', 'iy', 'm'], 'nan': ['a', 'i', 'm']}
        # 两个重叠声明只有并查集传递合并后才能将四种语言归为一行。
        self.groups = [['zh/a', 'ja:a'], ['ja/a', 'nan:a', 'en:aa']]
        self.vocabulary = build_vocabulary(self.inventory, merged_phoneme_groups=self.groups)

    def test_globals_shared_across_four_languages(self):
        for lang in self.inventory:
            self.assertEqual(resolve_phoneme_key(lang, 'AP'), 'AP')
            self.assertEqual(resolve_phoneme_key(lang, 'SP'), 'SP')
            self.assertNotIn(lang + ':AP', self.vocabulary)
            self.assertNotIn(lang + ':SP', self.vocabulary)
        self.assertNotEqual(self.vocabulary['AP'], self.vocabulary['SP'])
        self.assertEqual(self.vocabulary['<pad>'], 0)

    def test_slash_colon_normalization_is_exact(self):
        self.assertEqual(normalize_phoneme_key('zh/a'), 'zh:a')
        self.assertEqual(normalize_phoneme_key('ja:N'), 'ja:N')
        for key in ('', ':a', 'ja:', 'a', 'ja/a:b', 'ja::a', 'ja/a/x', 'ja/a ', ' ja:a'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                normalize_phoneme_key(key)

    def test_non_global_resolver_rejects_qualified_or_padding_input(self):
        self.assertEqual(resolve_phoneme_key('en', 'aa'), 'en:aa')
        self.assertEqual(resolve_phoneme_key('zh', 'en/iy'), 'en:iy')
        self.assertEqual(resolve_phoneme_key('zh', 'ja:a'), 'ja:a')
        for phone in ('ja/SP', 'en:AP', 'ja/a/b', 'ja/', '/a', '<pad>', '<PAD>', ' a', 'a b', ''):
            with self.subTest(phone=phone), self.assertRaises(ValueError):
                resolve_phoneme_key('zh', phone)
        for language in ('', 'zh/ja', 'zh:ja', '<pad>'):
            with self.subTest(language=language), self.assertRaises(ValueError):
                resolve_phoneme_key(language, 'a')

    def test_transitive_closure_preserves_all_keys_and_dense_ids(self):
        keys = ['zh:a', 'ja:a', 'nan:a', 'en:aa']
        self.assertEqual(len({self.vocabulary[k] for k in keys}), 1)
        self.assertTrue(all(k in self.vocabulary for k in keys))
        self.assertGreater(self.vocabulary[keys[0]], 0)
        size = vocabulary_size(self.vocabulary)
        self.assertLess(size, len(self.vocabulary))
        self.assertEqual(sorted(set(self.vocabulary.values())), list(range(size)))
        self.assertEqual(size, max(self.vocabulary.values()) + 1)

    def test_vocabulary_deterministic_for_inventory_and_group_order(self):
        reverse = {k: list(reversed(v)) for k, v in reversed(list(self.inventory.items()))}
        groups = [list(reversed(g)) for g in reversed(self.groups)]
        self.assertEqual(self.vocabulary, build_vocabulary(reverse, merged_phoneme_groups=groups))

    def test_globals_not_in_namespaced_groups_and_cannot_be_removed(self):
        for groups in ([['zh:AP', 'ja:a']], [['SP', 'ja:a']], [['zh:SP', 'ja:SP']]):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                build_vocabulary(self.inventory, merged_phoneme_groups=groups)
        for globals_ in ([], ['AP'], ['AP', 'SP', 'SP'], ['AP', 'SP', '<PAD>']):
            with self.subTest(globals_=globals_), self.assertRaises(ValueError):
                build_vocabulary(self.inventory, global_phonemes=globals_)

    def test_group_member_must_exist_in_correct_dictionary(self):
        for bad in ('zh:aa', 'ja:unknown', 'fr:a'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, '词典'):
                build_vocabulary(self.inventory, merged_phoneme_groups=[['zh:a', bad]])

    def test_padding_bool_negative_holes_and_global_alias_rejected(self):
        cases = []
        for key, value in (('<pad>', 1), ('zh:i', 0), ('zh:i', True), ('zh:i', -1), ('zh:i', 100)):
            bad = dict(self.vocabulary); bad[key] = value; cases.append(bad)
        bad = dict(self.vocabulary); bad['<PAD>'] = bad.pop('<pad>'); cases.append(bad)
        bad = dict(self.vocabulary); bad['AP'] = bad['SP']; cases.append(bad)
        bad = dict(self.vocabulary); bad['zh:SP'] = bad['SP']; cases.append(bad)
        bad = dict(self.vocabulary); bad['zh/a'] = bad.pop('zh:a'); cases.append(bad)
        for bad in cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_vocabulary(bad)

    def test_declared_alias_class_must_equal_actual_shared_rows(self):
        valid = validate_vocabulary(self.vocabulary, merged_phoneme_groups=self.groups)
        self.assertEqual(valid, self.vocabulary)
        with self.assertRaisesRegex(ValueError, '未由'):
            validate_vocabulary(self.vocabulary, merged_phoneme_groups=[])
        with self.assertRaisesRegex(ValueError, '闭包'):
            validate_vocabulary(self.vocabulary, merged_phoneme_groups=[*self.groups, ['zh:i', 'ja:i']])

    def test_size_uses_unique_ids_and_rejects_invalid_count_inputs(self):
        self.assertEqual(vocabulary_size(self.vocabulary), len(set(self.vocabulary.values())))
        for bad in ({}, {'<pad>': 0}, {'<pad>': 0, 'AP': 2}, {'<pad>': 0, 'AP': True}, {'<pad>': 0, 'a': 0, 'b': 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                vocabulary_size(bad)

    def tables(self):
        return {'vocabulary': self.vocabulary, 'speakers': {'old': 0, 'unused': 1},
                'languages': {k: i for i, k in enumerate(sorted(self.inventory))},
                **phoneme_metadata(self.vocabulary, merged_phoneme_groups=self.groups)}

    def test_three_tables_closed_and_identity_tables_still_bijections(self):
        tables = self.tables()
        self.assertEqual(validate_tables(tables), tables)
        for name in ('speakers', 'languages'):
            bad = deepcopy(tables); key = next(iter(bad[name])); bad[name][key] = len(bad[name])
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, '双射'):
                validate_tables(bad)
            bad = deepcopy(tables)
            values = list(bad[name]); bad[name][values[1]] = bad[name][values[0]]
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, '双射'):
                validate_tables(bad)
        bad = deepcopy(tables); bad['languages'] = {'zh': 0}
        with self.assertRaisesRegex(ValueError, 'languages'):
            validate_tables(bad)

    def test_metadata_tampering_is_not_silently_recomputed(self):
        bad = self.tables(); bad['vocab_size'] = len(self.vocabulary)
        with self.assertRaisesRegex(ValueError, 'vocab_size'):
            validate_tables(bad)
        bad = self.tables(); bad['dictionary_sha256'] = {'../v2/dictionary.txt': 'f' * 64}
        with self.assertRaisesRegex(ValueError, 'dictionary_sha256'):
            validate_tables(bad)

    def test_finetune_keeps_all_shared_rows_and_only_appends_speaker(self):
        tables = self.tables()
        records = [{'singer': 'new', 'language': lang,
                    'metadata': {'phone_events': [{'label': p, 'duration': 1} for p in ('AP', 'SP', 'a')]}}
                   for lang in ('zh', 'ja', 'nan')]
        retained, audit = _retain_tables(records, tables)
        for key in ('vocabulary', 'languages', *PHONEME_METADATA_FIELDS):
            self.assertEqual(retained[key], tables[key])
        self.assertEqual(retained['speakers'], {'old': 0, 'unused': 1, 'new': 2})
        self.assertEqual(audit['appended_speaker_rows'], {'new': 2})
        self.assertEqual(tables['speakers'], {'old': 0, 'unused': 1})

    def test_alignment_resolves_breath_rest_and_merged_vowels_without_changing_language(self):
        phones = [{'start': i / 3, 'end': (i + 1) / 3, 'duration': 1 / 3, 'label': p}
                  for i, p in enumerate(('AP', 'a', 'SP'))]
        notes = [{'start': 0, 'end': 1, 'duration': 1, 'rest': True, 'midi': 0}]
        alignments = []
        for lang_id, lang in enumerate(('zh', 'ja', 'nan')):
            a = alignment_from_events(phones, notes, num_samples=44100,
                vocabulary=self.vocabulary, language=lang, speaker_id=0, language_id=lang_id)
            self.assertEqual(int(a['language_id']), lang_id)
            np.testing.assert_array_equal(a['tokens'], [self.vocabulary['AP'], self.vocabulary[lang + ':a'], self.vocabulary['SP']])
            alignments.append(a)
        np.testing.assert_array_equal(alignments[0]['tokens'], alignments[1]['tokens'])
        np.testing.assert_array_equal(alignments[1]['tokens'], alignments[2]['tokens'])


class TestV3PhonemeDictionaryAndCache(unittest.TestCase):
    def setUp(self):
        parent = Path('artifacts/v3_phoneme_contract/test_runs')
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='contract_', dir=parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        if self.root.is_absolute():
            self.root = self.root.relative_to(Path.cwd())
        self.dict = self.root / 'dictionary.txt'
        self.dict.write_text('word_a\ta\nword_b\tb\n', encoding='utf-8')
        self.policy = normalize_phoneme_policy({'dictionaries': {'en': self.dict.as_posix(), 'ja': self.dict.as_posix()},
            'merged_phoneme_groups': [['en/a', 'ja:a']]})
        vocabulary = build_vocabulary(self.policy['phonemes_by_language'], self.policy['global_phonemes'], self.policy['merged_phoneme_groups'])
        self.tables = {'vocabulary': vocabulary, 'speakers': {'source': 0}, 'languages': {'en': 0, 'ja': 1},
            **phoneme_metadata(vocabulary, self.policy['global_phonemes'], self.policy['merged_phoneme_groups'], self.policy['dictionary_sha256'])}

    def test_real_dictionary_columns_and_core_shared_policy(self):
        inventories = load_dictionary_phonemes()
        self.assertEqual({k: len(v) for k, v in inventories.items()},
                         {'zh': 62, 'ja': 38, 'en': 51, 'ko': 38, 'nan': 57, 'yue': 73})
        self.assertNotIn('ka', inventories['ja'])
        self.assertIn('k', inventories['ja'])
        self.assertIn('N', inventories['ja'])
        config = yaml.safe_load(Path('configs/dataset.yaml').read_text(encoding='utf-8'))
        policy = normalize_phoneme_policy(config)
        vocabulary = build_vocabulary(policy['phonemes_by_language'], policy['global_phonemes'], policy['merged_phoneme_groups'])
        self.assertEqual(config['dictionaries']['yue'], 'dictionaries/dictionary-yue.txt')
        self.assertEqual(len(vocabulary), 323)
        self.assertEqual(vocabulary_size(vocabulary), 297)
        self.assertEqual(len(policy['merged_phoneme_groups']), 8)
        for group in policy['merged_phoneme_groups']:
            self.assertEqual(len({vocabulary[key] for key in group}), 1, group)
        # 韩语收音、松紧音和粤语长短韵母不能因拼写相近而共享 ID。
        for keys in [('ko:m', 'ko:M'), ('ko:n', 'ko:N'), ('ko:L', 'zh:l'),
                     ('ko:s', 'ko:ss', 'zh:s'), ('yue:ai', 'yue:aai', 'zh:ai')]:
            self.assertEqual(len({vocabulary[key] for key in keys}), len(keys), keys)
        self.assertEqual(vocabulary['zh:i'], vocabulary['en:iy'])
        self.assertEqual(vocabulary['zh:ai'], vocabulary['en:ay'])
        self.assertEqual(vocabulary['zh:s'], vocabulary['ja:s'])
        self.assertEqual(vocabulary['zh:m'], vocabulary['nan:m'])

    def test_project_aidol_extension_preserves_independent_original_event_codes(self):
        # 英语仅使用 dictionary-en.txt，EP/GS/VF 作为独立全局符号保留且不与合并组混用。
        config = yaml.safe_load(Path('configs/dataset.yaml').read_text(encoding='utf-8'))
        self.assertEqual(config['dictionaries']['en'], 'dictionaries/dictionary-en.txt')
        policy = normalize_phoneme_policy(config)
        vocab = build_vocabulary(policy['phonemes_by_language'], policy['global_phonemes'], policy['merged_phoneme_groups'])
        event_ids = {vocab[p] for p in ('EP', 'VF', 'GS')}
        self.assertEqual(len(event_ids), 3)
        self.assertFalse(event_ids & {vocab['AP'], vocab['SP'], 0})
        self.assertEqual(policy['global_phonemes'], ['AP', 'EP', 'GS', 'SP', 'VF'])
        self.assertEqual(list(policy['dictionaries']['en']), ['dictionaries/dictionary-en.txt'])

    def test_dictionary_format_empty_and_missing_files_fail_immediately(self):
        for body in ('word a b\n', 'word\t\n', 'word\ta\textra\n', '# empty\n', 'word\tja:a\n'):
            self.dict.write_text(body, encoding='utf-8')
            with self.subTest(body=body), self.assertRaises(ValueError):
                normalize_phoneme_policy({'dictionaries': {'en': self.dict.as_posix()}})
        with self.assertRaises(ValueError):
            normalize_phoneme_policy({'dictionaries': {'en': 'dictionaries/nonexistent.txt'}})

    def test_explicit_extension_dictionary_union_and_sha_bound(self):
        extra = self.root / 'extension.txt'
        extra.write_text('extended\textra\n', encoding='utf-8')
        policy = normalize_phoneme_policy({'dictionaries': {'en': [self.dict.as_posix(), extra.as_posix()]}})
        self.assertEqual(policy['phonemes_by_language']['en'], ['a', 'b', 'extra'])
        self.assertEqual(set(policy['dictionary_sha256']), {self.dict.as_posix(), extra.as_posix()})
        self.assertEqual(policy['dictionary_sha256'][extra.as_posix()], hashlib.sha256(extra.read_bytes()).hexdigest())
        self.assertEqual(self.policy['phonemes_by_language']['en'], ['a', 'b'])

    def registry(self):
        full, auto = self.root / 'full_label', self.root / 'no_label'
        full.mkdir(exist_ok=True); auto.mkdir(exist_ok=True)
        path = self.root / 'dataset.yaml'
        data = {'schema_version': 3, 'test_only': True, 'data_roots': {'full_label': full.as_posix(), 'auto_vocal2midi2': auto.as_posix()},
            'datasets': [], **{k: self.policy[k] for k in ('dictionaries', 'global_phonemes', 'merged_phoneme_groups')}}
        path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding='utf-8')
        return path

    def test_registry_digest_changes_when_only_dictionary_content_changes(self):
        path = self.registry()
        first = scan_registry(path)
        self.dict.write_text('word_a\ta\nword_b\tb\nnew_word\tc\n', encoding='utf-8')
        second = scan_registry(path)
        self.assertEqual(first['config_sha256'], second['config_sha256'])
        self.assertNotEqual(first['registry_sha256'], second['registry_sha256'])
        self.assertNotEqual(first['phoneme_policy']['dictionary_sha256'], second['phoneme_policy']['dictionary_sha256'])

    def test_registry_invalid_merged_phone_blocks_even_empty_stage(self):
        path = self.registry()
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
        data['merged_phoneme_groups'] = [['en:a', 'ja:invented']]
        path.write_text(yaml.safe_dump(data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '词典'):
            scan_registry(path)

    def make_cache(self, *, stage='pretrain', binding=None):
        split = {'seed': 20261208, 'validation_fraction': .1, 'group_assignments': {'source:song': 'train'}}
        binding = binding or {'test_only': True, 'registry': {'split_policy': split, 'phoneme_policy': self.policy}}
        cache = V3FeatureCache((self.root / 'cache').as_posix(), dataset_stage=stage, tables=self.tables, binding=binding)
        cache.put('original', fixture_arrays(), input_sha256='a' * 64,
            sample_metadata={'dataset_name': 'unit_fixture', 'label_mode': 'full_label',
                'quality_tier': 'high' if stage == 'finetune' else 'standard', 'stages': [stage]})
        cache.mark_complete(['original'])
        return cache

    def test_combined_tables_manifest_and_parent_inherit_all_metadata(self):
        cache = self.make_cache()
        disk = json.loads((cache.root / 'tables.json').read_bytes())
        manifest = _read_manifest_file(cache.path)
        for key in PHONEME_METADATA_FIELDS:
            self.assertEqual(disk[key], self.tables[key])
            self.assertEqual(manifest[key], self.tables[key])
            self.assertEqual(manifest['tables'][key], self.tables[key])
        tables, source, split = _read_parent_tables((self.root / 'cache').as_posix())
        self.assertEqual(tables, self.tables)
        self.assertEqual(split['seed'], 20261208)
        self.assertEqual(len(source['tables_sha256']), 64)
        reader = FrozenFeatureReader((self.root / 'cache/manifest.json').as_posix(), fixture_binding=cache.binding)
        self.assertEqual(reader.manifest['tables'], self.tables)
        self.assertEqual(reader[0]['tokens'].shape, (2,))
        # 元数据包含 int/list，三张映射只能显式循环 TABLE_NAMES。
        self.assertEqual({k: len(tables[k]) for k in TABLE_NAMES}, {'vocabulary': 7, 'speakers': 1, 'languages': 2})

    def test_conflicting_separate_tables_cannot_mask_complete_combined_policy(self):
        self.make_cache()
        root = self.root / 'cache'
        for name in TABLE_NAMES:
            (root / (name + '.json')).write_text(json.dumps(self.tables[name]), encoding='utf-8')
        self.assertEqual(read_tables_directory(root.as_posix()), self.tables)
        (root / 'languages.json').write_text(json.dumps({'ja': 0, 'en': 1}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '不一致'):
            read_tables_directory(root.as_posix())

    def test_old_prefixed_global_tables_never_auto_migrate(self):
        root = self.root / 'legacy'; root.mkdir()
        for name in TABLE_NAMES:
            data = deepcopy(self.tables[name])
            if name == 'vocabulary':
                data['ja:SP'] = data.pop('SP')
            (root / (name + '.json')).write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaises(ValueError):
            read_tables_directory(root.as_posix())

    def test_manifest_metadata_cannot_drift_from_tables(self):
        cache = self.make_cache()
        manifest = json.loads(cache.path.read_bytes())
        manifest['vocab_size'] = len(self.tables['vocabulary'])
        cache.path.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '元数据'):
            _read_manifest_file(cache.path)

    def test_same_output_rejects_cross_stage_or_policy_reuse(self):
        self.make_cache()
        with self.assertRaisesRegex(ValueError, '绑定变化'):
            V3FeatureCache((self.root / 'cache').as_posix(), dataset_stage='finetune', tables=self.tables, binding={'test_only': True})
        bad = deepcopy(self.tables); bad['dictionary_sha256'][self.dict.as_posix()] = 'f' * 64
        with self.assertRaisesRegex(ValueError, '绑定变化'):
            V3FeatureCache((self.root / 'cache').as_posix(), dataset_stage='pretrain', tables=bad, binding={'test_only': True})

    def test_finetune_parent_cannot_itself_be_finetune(self):
        self.make_cache(stage='finetune')
        with self.assertRaisesRegex(ValueError, 'pretrain'):
            _read_parent_tables((self.root / 'cache').as_posix())

    def test_source_helper_identity_changes_producer_digest(self):
        original = producer_binding()
        self.assertIn('basics/phonemes.py', original['producer'])
        self.assertIn('preprocessing/dataset_registry.py', original['producer'])
        self.assertIn('preprocessing/dataset_config.py', original['producer'])
        from preprocessing.v3_cache import sha256_file as real_sha
        def changed(path):
            return 'f' * 64 if Path(path).name == 'phonemes.py' else real_sha(path)
        with mock.patch('preprocessing.v3_cache.sha256_file', side_effect=changed):
            modified = producer_binding()
        self.assertNotEqual(original['producer'], modified['producer'])

    def test_dictionary_change_invalidates_new_and_frozen_reader(self):
        binding = producer_binding()
        binding['registry'] = {'phoneme_policy': self.policy}
        cache = self.make_cache(binding=binding)
        path = (self.root / 'cache/manifest.json').as_posix()
        reader = FrozenFeatureReader(path, require_core_support=False)
        self.dict.write_text('word_a\ta\nword_b\tb\nnew\tc\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '词典'):
            FrozenFeatureReader(path, require_core_support=False)
        with self.assertRaisesRegex(ValueError, '变化'):
            reader[0]

    def test_auto_event_validation_uses_global_keys_and_dictionary_inventory(self):
        options = {**{k: self.policy[k] for k in ('dictionaries', 'global_phonemes', 'merged_phoneme_groups')},
                   'vocabulary': self.tables['vocabulary']}
        validate_target_vocabulary(options['vocabulary'], self.policy)
        for lang in ('en', 'ja'):
            validate_target_phone_events([{'label': p} for p in ('AP', 'a', 'SP')], lang, options)
        with self.assertRaisesRegex(ValueError, 'oov'):
            validate_target_phone_events([{'label': 'nonexistent'}], 'ja', options)
        with self.assertRaises(ValueError):
            validate_target_vocabulary(['ja:SP'], self.policy)


if __name__ == '__main__':
    unittest.main(verbosity=2)
