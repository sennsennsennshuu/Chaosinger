"""真实落盘 small cache 的阶段绑定回归；只用内部小数组，不加载任何分析模型。

顶层阶段、binding 阶段和 binding SHA 必须同时可信。所有缓存创建在 artifacts
临时目录，篡改仅作用于本测试自己的 manifest；原音与其它门禁夹具保持原样。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from preprocessing.v3_contract import PROJECT_ROOT, canonical_json
from preprocessing.v3_cache import (V3FeatureCache, FrozenFeatureReader,
    _read_manifest_file, load_manifest)
from test.test_v3_preprocessing import fixture_arrays, TABLES


class CacheStageBindingTests(unittest.TestCase):
    def setUp(self):
        parent = Path('artifacts/test_cache_stage')
        parent.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='stage_', dir=parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve().relative_to(PROJECT_ROOT)
        self.arrays = fixture_arrays()
        # 两阶段均许可，确保拒绝真正来自清单/binding 冲突，而非条目质量或 stages。
        self.metadata = {'dataset_name': 'small_stage_fixture', 'label_mode': 'full_label',
                         'quality_tier': 'high', 'stages': ['pretrain', 'finetune']}

    def create_cache(self, stage='pretrain'):
        cache = V3FeatureCache((self.root / stage).as_posix(), dataset_stage=stage,
                               tables=TABLES, binding={'test_only': True})
        cache.put('full', self.arrays, input_sha256='a' * 64, sample_metadata=self.metadata)
        cache.mark_complete(['full'])
        return cache

    @staticmethod
    def read_document(cache):
        return json.loads(cache.path.read_bytes())

    @staticmethod
    def rehash(document):
        document['binding_sha256'] = hashlib.sha256(
            canonical_json(document['binding']).encode('utf-8')).hexdigest()

    @staticmethod
    def write_document(cache, document):
        cache.path.write_text(canonical_json(document) + '\n', encoding='utf-8')

    @staticmethod
    def snapshot(cache):
        # writer lock 的存活时间不属于数据承诺；只比较清单、ID 表、索引和两个数据块。
        paths = (cache.path, cache.root / 'tables.json', cache.index_path, *cache.data_paths.values())
        return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}

    def assert_stage_rejected(self, cache, document):
        self.write_document(cache, document)
        before = self.snapshot(cache)
        relative = cache.path.relative_to(PROJECT_ROOT).as_posix()
        for name, read in (
                ('manifest_parser', lambda: _read_manifest_file(cache.path)),
                ('public_loader', lambda: load_manifest(relative, verify=False,
                                                        fixture_binding=document['binding'])),
                ('frozen_reader', lambda: FrozenFeatureReader(relative, verify=False,
                                                              fixture_binding=document['binding']))):
            with self.subTest(reader=name), self.assertRaisesRegex(ValueError, '阶段.*不一致'):
                read()
        self.assertEqual(self.snapshot(cache), before)

    def test_matching_stages_roundtrip_real_dual_data_and_frozen_reader(self):
        for stage in ('pretrain', 'finetune'):
            with self.subTest(stage=stage):
                cache = self.create_cache(stage)
                document = _read_manifest_file(cache.path)
                self.assertEqual(document['dataset_stage'], stage)
                self.assertEqual(document['binding']['dataset_stage'], stage)
                reader = FrozenFeatureReader(cache.path.relative_to(PROJECT_ROOT).as_posix(),
                                             fixture_binding=cache.binding)
                self.assertEqual(len(reader), 1)
                self.assertTrue((reader[0]['physical_targets'] == self.arrays['physical_targets']).all())
                self.assertGreater(cache.data_paths['features'].stat().st_size, 0)
                self.assertGreater(cache.data_paths['analysis'].stat().st_size, 0)

    def test_top_stage_only_tamper_is_rejected_in_both_directions(self):
        for stage, other in (('pretrain', 'finetune'), ('finetune', 'pretrain')):
            with self.subTest(stage=stage):
                cache = self.create_cache(stage)
                document = self.read_document(cache)
                original_hash = document['binding_sha256']
                document['dataset_stage'] = other
                self.rehash(document)
                self.assertEqual(document['binding_sha256'], original_hash)
                self.assert_stage_rejected(cache, document)

    def test_binding_stage_only_tamper_is_rejected_with_or_without_rehash(self):
        for stage, other in (('pretrain', 'finetune'), ('finetune', 'pretrain')):
            cache = self.create_cache(stage)
            original = self.read_document(cache)
            for rehash in (False, True):
                with self.subTest(stage=stage, rehash=rehash):
                    document = deepcopy(original)
                    document['binding']['dataset_stage'] = other
                    if rehash:
                        self.rehash(document)
                    self.assert_stage_rejected(cache, document)

    def test_missing_binding_stage_is_rejected_even_with_valid_binding_hash(self):
        cache = self.create_cache()
        document = self.read_document(cache)
        document['binding'].pop('dataset_stage')
        self.rehash(document)
        self.assert_stage_rejected(cache, document)

    def test_consistent_stage_relabel_without_rehash_still_fails_binding_sha(self):
        cache = self.create_cache()
        document = self.read_document(cache)
        document['dataset_stage'] = 'finetune'
        document['binding']['dataset_stage'] = 'finetune'
        self.write_document(cache, document)
        with self.assertRaisesRegex(ValueError, '绑定 SHA'):
            _read_manifest_file(cache.path)

    def test_same_stage_binding_change_and_missing_hash_still_fail_sha(self):
        cache = self.create_cache()
        original = self.read_document(cache)
        for change in ('binding_change', 'missing_hash', 'wrong_hash'):
            with self.subTest(change=change):
                document = deepcopy(original)
                if change == 'binding_change':
                    document['binding']['extra_note'] = 'changed without rehash'
                elif change == 'missing_hash':
                    document.pop('binding_sha256')
                else:
                    document['binding_sha256'] = '0' * 64
                self.write_document(cache, document)
                with self.assertRaisesRegex(ValueError, '绑定 SHA'):
                    _read_manifest_file(cache.path)

    def test_constructor_rejects_explicit_wrong_stage_without_creating_cache(self):
        for test_only in (False, True):
            target = self.root / ('wrong_' + str(test_only))
            with self.subTest(test_only=test_only), self.assertRaisesRegex(ValueError, '阶段.*不一致'):
                V3FeatureCache(target.as_posix(), dataset_stage='finetune', tables=TABLES,
                               binding={'test_only': test_only, 'dataset_stage': 'pretrain'})
            self.assertFalse(target.exists())

    def test_manifest_commit_rejects_stage_mismatch_and_bad_hash_before_write(self):
        cache = self.create_cache()
        original = self.read_document(cache)
        before = self.snapshot(cache)
        for change in ('top_only', 'binding_only_rehash', 'bad_hash'):
            with self.subTest(change=change):
                document = deepcopy(original)
                if change == 'top_only':
                    document['dataset_stage'] = 'finetune'
                elif change == 'binding_only_rehash':
                    document['binding']['dataset_stage'] = 'finetune'
                    self.rehash(document)
                else:
                    document['binding_sha256'] = '0' * 64
                with self.assertRaises(ValueError):
                    cache._commit_manifest(document)
                self.assertEqual(self.snapshot(cache), before)

    def test_manifest_commit_rejects_consistent_stage_from_another_writer(self):
        cache = self.create_cache()
        document = self.read_document(cache)
        before = self.snapshot(cache)
        document['dataset_stage'] = 'finetune'
        document['binding']['dataset_stage'] = 'finetune'
        self.rehash(document)
        with self.assertRaises(ValueError):
            cache._commit_manifest(document)
        self.assertEqual(self.snapshot(cache), before)

    def test_live_writer_stage_drift_cannot_append_or_commit_payload(self):
        cache = self.create_cache()
        before = self.snapshot(cache)
        cache.dataset_stage = 'finetune'
        with self.assertRaisesRegex(ValueError, '阶段.*不一致'):
            cache.put('blocked', self.arrays, input_sha256='b' * 64, sample_metadata=self.metadata)
        self.assertEqual(self.snapshot(cache), before)

    def test_reopening_stage_tampered_cache_keeps_all_existing_payloads_unchanged(self):
        cache = self.create_cache()
        document = self.read_document(cache)
        document['dataset_stage'] = 'finetune'
        self.write_document(cache, document)
        before = self.snapshot(cache)
        with self.assertRaisesRegex(ValueError, '阶段.*不一致'):
            V3FeatureCache(cache.root.relative_to(PROJECT_ROOT).as_posix(), dataset_stage='pretrain',
                           tables=TABLES, binding={'test_only': True})
        self.assertEqual(self.snapshot(cache), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
