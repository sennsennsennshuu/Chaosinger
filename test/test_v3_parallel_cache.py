"""CUDA 流水线的双块提交回归：只在项目 work 里写临时缓存，不需 GPU。"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from preprocessing import cache_parallel as parallel
from preprocessing import v3_cache as core
from test.test_v3_preprocessing import TABLES, fixture_arrays


class BatchCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='parallel_', dir='work')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve().relative_to(core.PROJECT_ROOT).as_posix()
        self.cache = self.open_cache()
        self.cache.begin_run(['a', 'b'])
        self.arrays = fixture_arrays()
        self.summary = core.validate_feature_arrays(self.arrays)
        self.blocks = core._pack_blocks(self.arrays)
        self.meta = {'dataset_name': 'parallel_fixture', 'label_mode': 'full_label',
                     'quality_tier': 'high', 'stages': ['pretrain', 'finetune']}

    def open_cache(self):
        return core.V3FeatureCache(self.root, dataset_stage='pretrain',
            binding={'test_only': True}, tables=TABLES)

    def one(self, uid):
        identity = {**self.meta, 'uid': uid, 'split': 'train', 'input_sha256': uid * 64,
                    'item_input_sha256': uid * 64, 'feature_input_sha256': uid * 64,
                    'provenance': {}, 'source_record': {}}
        return identity, (deepcopy(self.summary), self.blocks.copy())

    def test_bad_second_entry_rolls_back_whole_batch_and_recovers_tail(self):
        # 第二条元信息损坏时，即使已经 fsync，也不得将第一条混入提交索引。
        first, bad = self.one('a'), self.one('b')
        bad[1][0]['num_frames'] += 1
        with ThreadPoolExecutor(2) as pool:
            with self.assertRaisesRegex(ValueError, '形状'):
                parallel._append(self.cache, [first, bad], pool, 0)
        self.assertFalse(self.cache._current()['items'])
        self.assertTrue(all(p.stat().st_size for p in self.cache.data_paths.values()))
        recovered = self.open_cache()
        self.assertTrue(all(p.stat().st_size == 0 for p in recovered.data_paths.values()))
        with ThreadPoolExecutor(2) as pool:
            parallel._append(recovered, [first, self.one('b')], pool, 0)
        result = recovered.mark_complete(['a', 'b'], verify_workers=2)
        # 用原串行读者独立重算覆盖，验证并行求和顺序与样本块。
        doc = core.load_manifest(recovered.path.relative_to(core.PROJECT_ROOT).as_posix(),
                                 fixture_binding=result['binding'])
        self.assertTrue(doc['complete'])
        self.assertEqual(doc['supervision_coverage']['samples'], 2)

    def test_parent_rejects_unpermitted_or_damaged_data(self):
        self.cache.put('a', self.arrays, input_sha256='a' * 64, sample_metadata=self.meta)
        doc = self.cache.mark_complete(['a'])
        entry = doc['items']['a']
        self.assertEqual(parallel._read_parent(self.cache.root, entry)[1], self.blocks)
        with self.assertRaises(ValueError):
            parallel._read_parent(self.cache.root, {**entry, 'stages': ['pretrain']})
        with self.cache.data_paths['analysis'].open('r+b') as handle:
            byte = handle.read(1)
            handle.seek(0)
            handle.write(bytes([byte[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, '损坏'):
            parallel._read_parent(self.cache.root, entry)

    def test_changed_provenance_prevents_parent_reuse(self):
        old = self.one('a')[0]
        for key, value in [('split', 'valid'), ('feature_input_sha256', '0' * 64),
                           ('stages', ['pretrain']), ('item_input_sha256', 'b' * 64)]:
            with self.subTest(key=key):
                self.assertFalse(parallel._same_input(old, {**old, key: value}))


if __name__ == '__main__':
    unittest.main()
