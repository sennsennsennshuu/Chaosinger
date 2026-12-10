"""显式选择已封口真实缓存的只读训练/恢复门禁，与随机夹具分开记账。"""
import json
import os
from pathlib import Path
import tempfile
import unittest

from basics.config import PROJECT_ROOT
from preprocessing.v3_cache import FrozenFeatureReader
from training.runner import Trainer
from utils.checkpoint import read_checkpoint, atomic_json, file_sha256
from test.test_v3_training_integration import ROOT, small_config, tree_equal
from test.test_v3_original_fixture import original_fixture_guard, verify_original_fixtures, FIXTURE_ROOT


@unittest.skipUnless(os.environ.get('CHAOSINGER_REAL_TRAINING_MANIFEST'),
    '真实样本门禁需显式指定已按当前producer封口的 CHAOSINGER_REAL_TRAINING_MANIFEST')
class TrainingRealCacheTests(unittest.TestCase):
    @original_fixture_guard()
    def test_real_readonly_variance_and_acoustic_pcnsf_resume_next_update_exact(self):
        manifest=os.environ['CHAOSINGER_REAL_TRAINING_MANIFEST']
        # 两条真实句子是集成门禁，不冒充所有物理头均有支持的正式完整语料。
        # 仍严格验证当前producer/source SHA、完整ID表和每个真实特征块。
        reader=FrozenFeatureReader(manifest,verify=True,require_core_support=False)
        self.addCleanup(reader.close)
        def create_trainer(config):
            # 每个 Trainer 拥有自己的 reader 生命周期；run() 完成即关闭该句柄。
            # 审计 reader 只用于检查身份，不能跨多个独立 Trainer 复用已关闭的资源。
            owned=FrozenFeatureReader(manifest,verify=True,require_core_support=False)
            self.addCleanup(owned.close)
            return Trainer(config,manifest,engineering=True,feature_reader=owned)
        # 必须绑定当前 v3 共用原音回执，不能把其它工程/旧缓存伪装成本轮v3真实门禁。
        source_records=[entry.get('source_record', {}) for entry in reader.entries]
        expected_origin=(FIXTURE_ROOT/'origin.json').as_posix()
        if not source_records or any(
                (record.get('source_identity') or {}).get('file')!=expected_origin for record in source_records):
            raise ValueError('真实训练门禁只接受统一 test_only 原音回执绑定的当前 v3 缓存')
        before=file_sha256(PROJECT_ROOT/manifest)
        ROOT.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(prefix='real_',dir=ROOT)
        self.addCleanup(temporary.cleanup)
        root=Path(temporary.name).resolve().relative_to(PROJECT_ROOT)
        reports={}
        parent=None
        for task in ('variance','acoustic'):
            baseline=small_config(root/(task+'_baseline'),task)
            resumed=small_config(root/(task+'_resumed'),task)
            for config in (baseline,resumed):
                config.training.dataset_stage=reader.manifest['dataset_stage']
                config.training.variance_checkpoint=parent
                config.training.accumulate_grad_batches=1
            full=create_trainer(baseline)
            full.run(steps=3)
            split=create_trainer(resumed)
            split.run(steps=2)
            recovered=create_trainer(resumed)
            self.assertEqual(recovered.step,2)
            recovered.run(steps=1)
            expected=read_checkpoint(baseline.training.output_dir+'/latest.json')
            actual=read_checkpoint(resumed.training.output_dir+'/latest.json')
            for name in ('model','optimizer','ema','schedule','rank_states'):
                tree_equal(self,expected[name],actual[name],task+'/'+name)
            if task=='variance':parent=resumed.training.output_dir+'/latest.json'
            reports[task]={'successful_updates':3,'split_updates':2,'resumed_updates':1,
                'next_update_bitwise_equal':True,'tables':{key:len(actual['tables'][key]) for key in ('vocabulary','speakers','languages')},
                'vocab_size':actual['tables']['vocab_size']}
        self.assertEqual(before,file_sha256(PROJECT_ROOT/manifest))
        fixture_audit = verify_original_fixtures()
        atomic_json(PROJECT_ROOT/ROOT/'real_report.json',{'schema_version':3,'passed':True,
            'manifest':manifest,'manifest_sha256':before,'reader_identity':reader.identity,
            'num_frames':reader.manifest['num_frames'],'num_items':reader.manifest['num_items'],
            'dataset_stage':reader.manifest['dataset_stage'],'producer_binding':reader.manifest['binding_sha256'],
            'test_input_copies_modified':False,
            'fixture_mode':fixture_audit['fixture_mode'],'input_scope':'immutable_test_copies',
            'scope':fixture_audit['scope'],
            'external_source_updates':fixture_audit['external_source_updates'],
            'origin_sha256':fixture_audit['origin_sha256'],
            'formal_model_training':False,'tasks':reports})


if __name__=='__main__':unittest.main()
