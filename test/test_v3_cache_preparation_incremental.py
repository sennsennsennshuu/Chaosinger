"""G增量正式特征入口集成：真实音频/DSP，显式分析替身，不冒认实模型验收。"""
from copy import deepcopy
import unittest
from preprocessing.v3_cache import prepare_cache
import test.test_v3_stereo_contract as stereo_fixture
from test.test_v3_preprocessing import TABLES


class IncrementalPreparationTests(unittest.TestCase):
    def setUp(self):
        self.helper = stereo_fixture.TestV3StereoCacheResume('runTest')
        self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)

    def run_prepare(self, records=None, **options):
        helper=self.helper
        return prepare_cache(records or [helper.record], helper.output, dataset_stage='pretrain',
            tables=TABLES, analyzer=object(), rmvpe_extractor=helper.rmvpe, **options)

    def test_new_item_appends_and_unchanged_item_does_not_call_extractors(self):
        self.run_prepare();first=self.helper.manifest()
        added=deepcopy(self.helper.record);added['uid']='second';added['dataset_name']='another_tone'
        report=self.run_prepare([self.helper.record,added], incremental=True,
                                registry_binding={'registry_sha256':'f'*64})
        self.assertEqual((report['generated'],report['reused']),(1,1))
        self.assertEqual(self.helper.rmvpe.extract.call_count,2)
        self.assertEqual(self.helper.feature_mock.call_count,2)
        second=self.helper.manifest()
        self.assertEqual(first['items']['stereo:one']['payloads'],second['items']['stereo:one']['payloads'])

    def test_analysis_only_changes_local_quality_without_rmvpe_or_features_write(self):
        self.run_prepare();before=self.helper.manifest()['items']['stereo:one']['payloads']['features']
        size=(self.helper.root/'cache/features.data').stat().st_size
        report=self.run_prepare(recompute_analysis_only=True,
            preprocessing_options={'min_observation_quality':.99})
        self.assertEqual(report['generated'],1)
        self.assertEqual(self.helper.rmvpe.extract.call_count,1)
        self.assertEqual(before,self.helper.manifest()['items']['stereo:one']['payloads']['features'])
        self.assertEqual(size,(self.helper.root/'cache/features.data').stat().st_size)

    def test_global_loudness_recipe_is_bound_to_single_item_input(self):
        self.helper.record['source_record']['auto_labeling_options']={'loudness_norm_enabled':True,
            'target_lufs':-19.,'peak_ceiling_dbfs':-1.,'max_gain_db':18.}
        self.run_prepare();before=self.helper.manifest()['items']['stereo:one']['item_input_sha256']
        self.helper.record['source_record']['auto_labeling_options']['target_lufs']=-21.
        report=self.run_prepare(incremental=True)
        after=self.helper.manifest()['items']['stereo:one']['item_input_sha256']
        self.assertNotEqual(before,after);self.assertEqual(report['generated'],1)

    def test_unbound_local_vr_checkpoint_rejected_before_model_execution(self):
        self.helper.record['preprocessing']={'vr_checkpoint':'checkpoints/other/model.pt'}
        with self.assertRaisesRegex(ValueError,'不同VR权重'):
            self.run_prepare()
        self.helper.rmvpe.extract.assert_not_called()

if __name__=='__main__':unittest.main(verbosity=2)
