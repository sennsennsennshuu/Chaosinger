"""G节真实双data增删改紧缩与断电恢复；不加载任何训练/分析网络。"""
from __future__ import annotations
from copy import deepcopy
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest import mock
import numpy as np
from preprocessing.v3_cache import V3FeatureCache,load_manifest,FrozenFeatureReader
from preprocessing.cache_incremental import publish_transaction,recover_transaction,_stage
from test.test_v3_preprocessing import TABLES,fixture_arrays

class IncrementalCacheTests(unittest.TestCase):
    def setUp(self):
        parent=Path('artifacts/test_g_incremental');parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve().relative_to(Path.cwd().resolve())
        self.tables=deepcopy(TABLES)
        self.binding={'test_only':True,'revision':1,'registry':{'config_sha256':'a'*64}}
        self.cache=V3FeatureCache(self.root.as_posix(),dataset_stage='pretrain',binding=self.binding,tables=self.tables)
        self.arrays=fixture_arrays()
        self.meta={'dataset_name':'one','label_mode':'full_label','stages':['pretrain'],'quality_tier':'standard'}
        self.cache.put('a',self.arrays,input_sha256='a'*64,sample_metadata=self.meta,feature_input_sha256='f'*64)
        self.cache.mark_complete(['a'])
    def reopen(self,**kw):
        return V3FeatureCache(self.root.as_posix(),dataset_stage='pretrain',binding=self.binding,tables=self.tables,**kw)
    def test_unchanged_item_lookup_reuses_offsets_without_decoding(self):
        entry=self.cache._current()['items']['a']
        with mock.patch('preprocessing.v3_cache._load_payload',side_effect=AssertionError('O(1)不能解压')):
            self.assertTrue(self.cache.entry_matches('a',item_input_sha256='a'*64))
            self.assertFalse(self.cache.entry_matches('a',item_input_sha256='b'*64))
        self.assertEqual(entry,self.cache._current()['items']['a'])
    def test_registry_change_and_new_speaker_append_preserve_existing_blocks(self):
        before=self.cache._current()['items']['a']['payloads']
        self.binding['registry']['config_sha256']='b'*64;self.tables['speakers']['new']=1
        cache=self.reopen(incremental=True)
        arrays={k:v.copy() for k,v in self.arrays.items()};arrays['speaker_id']=np.array(1,np.int64)
        cache.put('b',arrays,input_sha256='b'*64,sample_metadata={**self.meta,'dataset_name':'two'})
        doc=cache.mark_complete(['a','b'])
        self.assertEqual(doc['items']['a']['payloads'],before)
        self.assertEqual(doc['tables']['speakers']['test_singer'],0)
        self.assertNotEqual(doc['binding_sha256'],self.cache.binding_sha256)
    def test_core_change_or_old_speaker_reorder_rejected(self):
        self.binding['revision']=2
        with self.assertRaisesRegex(ValueError,'core_producer'):self.reopen(incremental=True)
        self.binding['revision']=1;self.tables['speakers']={'test_singer':1,'new':0}
        with self.assertRaisesRegex(ValueError,'歌手表'):self.reopen(incremental=True)
    def test_remove_dataset_retires_bytes_and_does_not_recompute_others(self):
        self.cache.put('b',self.arrays,input_sha256='b'*64,sample_metadata={**self.meta,'dataset_name':'two'})
        self.cache.mark_complete(['a','b']);before=self.cache._current()['items']['a']['payloads']
        self.assertEqual(self.cache.remove(dataset_names=['two']),['b'])
        doc=self.cache.mark_complete(['a'])
        self.assertEqual(doc['items']['a']['payloads'],before)
        self.assertTrue(doc['cleanup'])
    def test_analysis_update_only_appends_analysis_and_reuses_features(self):
        before=self.cache._current()['items']['a']['payloads'];size=self.cache.data_paths['features'].stat().st_size
        arrays={k:v.copy() for k,v in self.arrays.items()};arrays['onset_features'][:]=0
        self.cache.put('a',arrays,input_sha256='c'*64,sample_metadata=self.meta,analysis_only=True,feature_input_sha256='f'*64)
        doc=self.cache.mark_complete(['a'])
        self.assertEqual(doc['items']['a']['payloads']['features'],before['features'])
        self.assertEqual(self.cache.data_paths['features'].stat().st_size,size)
        self.assertTrue(all('features' not in x['payloads'] for x in doc['cleanup']))
    def test_analysis_update_rejects_changed_mel(self):
        arrays={k:v.copy() for k,v in self.arrays.items()};arrays['mel']+=.01
        with self.assertRaisesRegex(ValueError,'基础特征'):self.cache.put('a',arrays,input_sha256='d'*64,sample_metadata=self.meta,analysis_only=True)
    def test_compact_copies_only_active_blocks_zero_models_and_preserves_values(self):
        self.cache.put('b',self.arrays,input_sha256='b'*64,sample_metadata={**self.meta,'dataset_name':'two'})
        self.cache.mark_complete(['a','b']);self.cache.remove(uids=['a']);self.cache.mark_complete(['b'])
        before=self.cache.get('b');result=self.cache.compact()
        self.assertLess(result['after_bytes'],result['before_bytes']);self.assertEqual(result['model_calls'],0)
        doc=load_manifest((self.root/'manifest.json').as_posix(),fixture_binding=self.cache.binding)
        self.assertEqual(doc['cleanup'],[])
        for key,value in before.items():np.testing.assert_array_equal(value,self.cache.get('b')[key])
    def test_frozen_reader_refuses_incremental_change(self):
        reader=FrozenFeatureReader((self.root/'manifest.json').as_posix(),fixture_binding=self.cache.binding)
        self.cache.put('a',self.arrays,input_sha256='c'*64,sample_metadata=self.meta)
        with self.assertRaises(ValueError):reader.load_entry(reader.entries[0])
    def test_transaction_interruption_recovers_all_remaining_files(self):
        first=_stage(self.root,'tables.json',b'first');second=_stage(self.root,'manifest.json',b'second')
        import preprocessing.cache_incremental as inc
        original=inc.os.replace;calls=[]
        def interrupt(src,dst):
            if Path(dst).name=='manifest.json':raise OSError('模拟断电')
            calls.append(Path(dst).name);return original(src,dst)
        with mock.patch.object(inc.os,'replace',side_effect=interrupt):
            with self.assertRaisesRegex(OSError,'断电'):publish_transaction(self.root,{'tables.json':first,'manifest.json':second})
        self.assertTrue((self.root/'.incremental-transaction.json').exists())
        self.assertTrue(recover_transaction(self.root))
        self.assertEqual((self.root/'tables.json').read_bytes(),b'first')
        self.assertEqual((self.root/'manifest.json').read_bytes(),b'second')
        self.assertFalse((self.root/'.incremental-transaction.json').exists())

    def test_pure_maintenance_deletes_to_empty_without_loading_models_or_csv(self):
        from preprocessing.v3_cache import maintain_cache
        with mock.patch('preprocessing.v3_cache.V3Analyzer', side_effect=AssertionError('不能运行ONNX')), \
             mock.patch('preprocessing.rmvpe.RMVPEExtractor', side_effect=AssertionError('不能运行RMVPE')):
            result = maintain_cache(self.root.as_posix(), dataset_stage='pretrain', remove_uids=['a'],
                                    compact=True, fixture_binding=self.cache.binding)
        self.assertEqual(result['model_calls'], 0)
        self.assertEqual(result['num_items'], 0)
        self.assertEqual(result['compaction']['after_bytes'], 0)
        doc = load_manifest((self.root/'manifest.json').as_posix(), fixture_binding=self.cache.binding)
        self.assertTrue(doc['complete'])
        self.assertEqual(doc['supervision_coverage']['samples'], 0)

    def test_pipeline_maintenance_does_not_require_registry_or_parent_tables(self):
        from preprocessing.pipeline import prepare_registered
        from preprocessing.v3_cache import maintain_cache
        with mock.patch('preprocessing.pipeline.scan_registry', side_effect=AssertionError('不能扫描原始目录')), \
             mock.patch('preprocessing.v3_cache.maintain_cache', return_value={'model_calls': 0}) as maintenance:
            result = prepare_registered('不存在的配置.yaml', stage='finetune', output_dir=self.root.as_posix(), compact=True)
        self.assertEqual(result['model_calls'], 0)
        maintenance.assert_called_once()

    def test_prune_rejects_partial_dataset_selection_before_mutation(self):
        from preprocessing.pipeline import prepare_registered
        for extra in ({'limit': 1}, {'dataset_names': ['one']}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, '完整阶段'):
                prepare_registered(stage='pretrain', output_dir=self.root.as_posix(), prune_removed=True, **extra)
        self.assertEqual(self.cache._current()['num_items'] if 'num_items' in self.cache._current() else len(self.cache._current()['items']), 1)

if __name__=='__main__':unittest.main(verbosity=2)
