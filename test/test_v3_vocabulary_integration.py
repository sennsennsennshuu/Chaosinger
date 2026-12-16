"""E 节消费者专项门禁：真实共享行、缓存继承、热启动与原生检查点加载。

所有网络都使用内部小 dataclass 夹具，不创建正式小 YAML，不运行训练循环。
检查点与特征缓存真实落盘再读回；仅原生加载的小结构配置解析入口允许注入，
权重读取、共享 ID、严格 state_dict 和音素解析都执行真实生产代码。
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

from basics.config import config_fingerprint
from basics.contract import contract
from basics.phonemes import build_vocabulary, phoneme_metadata, resolve_phoneme_key, vocabulary_size
from deployment.speakers import validate_deployment_tables, validate_table
from deployment.onnx import _example
from deployment.split_onnx import VarianceGraph, AcousticGraph
from inference.native import load_model_checkpoint
from inference.native_score import plan_score
from preprocessing.pipeline import _read_parent_tables, _retain_tables
from preprocessing.v3_cache import V3FeatureCache, FrozenFeatureReader, read_tables_directory, validate_tables
from preprocessing.v3_features import extract_features
from training.runner import _build, source_identity
from training.transfer import configure_stage, initialize_transfer
from training.v3_data import V3Dataset
from test.test_v3_onnx_export import fixture_config
from test.test_v3_preprocessing import fixture
from utils.checkpoint import CheckpointError


def shared_tables():
    """真实词典中存在的四语种音素，重叠组形成四语种元音传递闭包。"""
    groups = [['zh:a','ja:a'], ['ja:a','en:aa'], ['en:aa','nan:a']]
    inventory = {'zh':['a','b'], 'ja':['a','b'], 'en':['aa','b'], 'nan':['a','b']}
    vocabulary = build_vocabulary(inventory, merged_phoneme_groups=groups)
    return validate_tables({'vocabulary':vocabulary, 'speakers':{'original':0},
        'languages':{'zh':0,'ja':1,'en':2,'nan':3}, **phoneme_metadata(vocabulary, merged_phoneme_groups=groups)})


def changed_vocabulary(tables, vocabulary):
    """按修改后的真实行生成完整组声明，负例不会先被无关稀疏ID错误挡住。"""
    metadata = validate_deployment_tables({'vocabulary':vocabulary, 'speakers':tables['speakers'],
                                          'languages':tables['languages']})
    return validate_tables(metadata)


def dense_vocabulary(vocabulary):
    """仅用于构造合并负例；保持0为Padding并压紧剩余唯一ID。"""
    rows = {old:new for new,old in enumerate(sorted(set(vocabulary.values())))}
    return {key:rows[row] for key,row in vocabulary.items()}


class VocabularyConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.root = Path('artifacts') / ('test_v3_vocabulary_consumers_' + uuid4().hex)
        self.root.mkdir(parents=True)
        self.tables = shared_tables()

    def tearDown(self):
        shutil.rmtree(self.root)

    def save_parent(self, task='variance'):
        """写真实安全checkpoint；每行权重标记不同数值，让错行必定可观测。"""
        config = fixture_config(task)
        model = _build(config, self.tables)
        with torch.no_grad():
            for row in range(model.phone.num_embeddings):
                model.phone.weight[row].fill_(row + .125)
            model.speaker.weight.fill_(.875)
        raw = deepcopy(model.state_dict())
        ema = deepcopy(raw)
        ema['phone.weight'] += .25
        ema['speaker.weight'] += .5
        payload = {'schema_version':3, 'interface':'chaosinger.v3.checkpoint.v1', 'step':1,
            'task':task, 'config':config.to_dict(), 'config_hash':config_fingerprint(config),
            'state_contract':contract(), 'tables':deepcopy(self.tables), 'model':raw, 'ema':ema}
        path = self.root / (task + '_parent.pt')
        torch.save(payload, path)
        return config, payload, path.as_posix()

    def target_model(self, task, tables):
        config = fixture_config(task)
        configure_stage(config, 'finetune')
        return _build(config, tables)

    def test_shared_ids_construct_var_and_aco_without_dead_rows(self):
        vocabulary = self.tables['vocabulary']
        self.assertLess(vocabulary_size(vocabulary), len(vocabulary))
        for task in ('variance','acoustic'):
            model = _build(fixture_config(task), self.tables)
            self.assertEqual(model.phone.num_embeddings, vocabulary_size(vocabulary))
            ids = torch.tensor([vocabulary[key] for key in ('zh:a','ja:a','en:aa','nan:a')])
            embedded = model.phone(ids)
            torch.testing.assert_close(embedded, embedded[:1].expand_as(embedded), rtol=0, atol=0)
        for language in self.tables['languages']:
            self.assertEqual(resolve_phoneme_key(language,'AP'), 'AP')
            self.assertEqual(resolve_phoneme_key(language,'SP'), 'SP')

    def test_padding_globals_and_identity_bijections_are_enforced(self):
        self.assertEqual(validate_table(self.tables['vocabulary'],'vocabulary'), self.tables['vocabulary'])
        for name, mapping in (('speakers',{'a':0,'b':0}), ('languages',{'zh':0,'ja':0})):
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_table(mapping,name)
        for mapping in ({'<PAD>':0,'AP':1,'SP':2}, {'<pad>':0,'AP':1,'SP':2,'zh:a':0},
                        {'<pad>':0,'AP':1,'SP':2,'UNDECLARED':3}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                validate_table(mapping,'vocabulary')

    def test_raw_and_ema_transfer_preserve_each_shared_row_for_both_tasks(self):
        for task in ('variance','acoustic'):
            _, payload, parent = self.save_parent(task)
            target = deepcopy(self.tables)
            target['speakers'] = {'new':0,'original':1}
            for use_ema, key in ((True,'ema'),(False,'model')):
                model = self.target_model(task,target)
                rng = torch.get_rng_state().clone()
                report = initialize_transfer(model,parent,tables=target,use_ema=use_ema,engineering=True)
                torch.testing.assert_close(model.phone.weight,payload[key]['phone.weight'],rtol=0,atol=0)
                torch.testing.assert_close(model.speaker.weight[1],payload[key]['speaker.weight'][0],rtol=0,atol=0)
                self.assertEqual(report['source_vocab_size'], vocabulary_size(target['vocabulary']))
                self.assertTrue(report['vocabulary_unchanged'])
                self.assertTrue(report['phoneme_metadata_unchanged'])
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertEqual(report['reset'],['optimizer','learning_rate','step','rng','sampler','ema_updates'])

    def assert_transfer_rejected_atomically(self, parent, tables, message):
        """所有词表/策略拒绝均发生在任何模型写入之前，训练RNG也不得被推进。"""
        model = self.target_model('variance',tables)
        before, rng = deepcopy(model.state_dict()), torch.get_rng_state().clone()
        with self.assertRaisesRegex(CheckpointError,message):
            initialize_transfer(model,parent,tables=tables,engineering=True)
        for name,value in model.state_dict().items():
            torch.testing.assert_close(value,before[name],rtol=0,atol=0)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_same_group_alias_addition_is_rejected_atomically(self):
        _, _, parent = self.save_parent()
        vocabulary = dict(self.tables['vocabulary'])
        vocabulary['en:ah'] = vocabulary['zh:a']
        target = changed_vocabulary(self.tables,vocabulary)
        self.assert_transfer_rejected_atomically(parent,target,'vocabulary')

    def test_id_reorder_is_rejected_atomically_even_when_shared_classes_are_preserved(self):
        _, _, parent = self.save_parent()
        vocabulary = dict(self.tables['vocabulary'])
        first,second = vocabulary['zh:a'],vocabulary['zh:b']
        vocabulary = {key:(second if row==first else first if row==second else row) for key,row in vocabulary.items()}
        target = changed_vocabulary(self.tables,vocabulary)
        self.assert_transfer_rejected_atomically(parent,target,'vocabulary')

    def test_distinct_new_phoneme_class_is_rejected_without_random_initialization(self):
        _, _, parent = self.save_parent()
        vocabulary = dict(self.tables['vocabulary'])
        vocabulary['en:ae'] = vocabulary_size(vocabulary)
        target = changed_vocabulary(self.tables,vocabulary)
        self.assert_transfer_rejected_atomically(parent,target,'vocabulary')

    def test_merged_and_dictionary_metadata_changes_are_rejected_atomically(self):
        _, _, parent = self.save_parent()
        target = deepcopy(self.tables)
        # 同一闭包的不同组声明仍改变被冻结的跨阶段策略，不能悄悄替换。
        target['merged_phoneme_groups'] = [['en:aa','ja:a','nan:a','zh:a']]
        target = validate_tables(target)
        self.assert_transfer_rejected_atomically(parent,target,'merged_phoneme_groups')
        target = deepcopy(self.tables)
        target['dictionary_sha256'] = {'dictionaries/opencpop-extension.txt':'1'*64}
        self.assert_transfer_rejected_atomically(parent,target,'dictionary_sha256')

    def test_missing_source_or_target_policy_metadata_is_rejected_atomically(self):
        _, payload, _ = self.save_parent()
        for field in ('vocab_size','global_phonemes','merged_phoneme_groups','dictionary_sha256'):
            source = deepcopy(payload)
            source['tables'].pop(field)
            path = self.root/('missing_'+field+'.pt')
            torch.save(source,path)
            self.assert_transfer_rejected_atomically(path.as_posix(),self.tables,'词表元数据')
            target = deepcopy(self.tables);target.pop(field)
            valid = self.root/'variance_parent.pt'
            self.assert_transfer_rejected_atomically(valid.as_posix(),target,'词表元数据')

    def test_split_merge_and_removed_old_keys_fail_before_any_tensor_mutation(self):
        _, _, parent = self.save_parent()
        vocabulary = self.tables['vocabulary']
        split = dict(vocabulary); split['ja:a'] = vocabulary_size(vocabulary)
        merge = dict(vocabulary)
        old_b, old_a = merge['zh:b'], merge['zh:a']
        merge = dense_vocabulary({key:(old_a if row==old_b else row) for key,row in merge.items()})
        removed = dict(vocabulary); removed['en:ah'] = removed.pop('en:aa')
        for kind, candidate in (('split',split),('merge',merge),('removed',removed)):
            target = changed_vocabulary(self.tables,candidate)
            model = self.target_model('variance',target)
            before = deepcopy(model.state_dict())
            with self.subTest(kind=kind), self.assertRaises(CheckpointError):
                initialize_transfer(model,parent,tables=target,engineering=True)
            for name,value in model.state_dict().items():
                torch.testing.assert_close(value,before[name],rtol=0,atol=0)

    def test_dry_run_validates_frozen_tables_without_loading_or_advancing_rng(self):
        _, _, parent = self.save_parent()
        model = self.target_model('variance',self.tables)
        before, rng = deepcopy(model.state_dict()), torch.get_rng_state().clone()
        report = initialize_transfer(model,parent,tables=self.tables,dry_run=True,engineering=True)
        self.assertTrue(report['dry_run'])
        for name,value in model.state_dict().items():
            torch.testing.assert_close(value,before[name],rtol=0,atol=0)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_native_checkpoint_loads_real_merged_weights_for_both_tasks(self):
        for task in ('variance','acoustic'):
            config,payload,parent = self.save_parent(task)
            # 只注入小dataclass配置；实际PT读取、SHA、state_dict与meta+assign均照常执行。
            with patch('inference.native.config_from_dict',return_value=config):
                model, observed = load_model_checkpoint(parent)
            self.assertEqual(model.phone.num_embeddings,self.tables['vocab_size'])
            self.assertEqual(observed['global_phonemes'],self.tables['global_phonemes'])
            self.assertEqual(observed['merged_phoneme_groups'],self.tables['merged_phoneme_groups'])
            torch.testing.assert_close(model.phone.weight,payload['ema']['phone.weight'],rtol=0,atol=0)
            self.assertTrue(all(buffer.device.type == 'cpu' for buffer in model.buffers()))
            # 验证meta恢复后的真实VAR/ACO前向，覆盖RoPE等非持久缓存重建。
            expected = _build(config,self.tables).eval()
            expected.load_state_dict(payload['ema'],strict=True)
            cls = VarianceGraph if task=='variance' else AcousticGraph
            reference, actual = cls(expected).eval(), cls(model).eval()
            case = _example(model,batch_size=1,frames=5,tokens=3)
            with torch.inference_mode():
                for left,right in zip(reference(*(case[name] for name in reference.input_names)),
                        actual(*(case[name] for name in actual.input_names)),strict=True):
                    torch.testing.assert_close(left,right,rtol=0,atol=0)

    def test_pretrain_tables_dir_cache_and_finetune_keep_rows_and_policy(self):
        values = fixture(seconds=.72)
        values['alignment']['tokens'] = np.array([self.tables['vocabulary']['zh:a'],self.tables['vocabulary']['zh:b']],np.int64)
        arrays = extract_features(**values)
        parent_root = self.root/'pretrain_cache'
        cache = V3FeatureCache(parent_root.as_posix(),dataset_stage='pretrain',tables=self.tables,
                              binding={'test_only':True,'fixture':'merged_vocabulary_inheritance'})
        for split in ('train','valid'):
            cache.put(split,arrays,input_sha256='1'*64,split=split,sample_metadata={
                'dataset_name':'merged_internal_fixture','label_mode':'full_label','quality_tier':'high','stages':['pretrain']})
        cache.mark_complete(['train','valid'])
        inherited = read_tables_directory(parent_root.as_posix())
        recovered, source, _ = _read_parent_tables(parent_root.as_posix())
        self.assertEqual(inherited,self.tables)
        self.assertEqual(recovered,self.tables)
        self.assertEqual(source['tables_sha256'],cache.tables_sha256)
        catalogue = [{'singer':'new','language':'ja','metadata':{'phone_events':[
            {'label':'a','duration':.2},{'label':'SP','duration':.1}]}}]
        target, extension = _retain_tables(catalogue,inherited)
        self.assertEqual(target['vocabulary'],self.tables['vocabulary'])
        self.assertEqual(target['merged_phoneme_groups'],self.tables['merged_phoneme_groups'])
        self.assertEqual(target['speakers'],{'original':0,'new':1})
        self.assertTrue(extension['vocabulary_unchanged'])
        fin_root = self.root/'finetune_cache'
        child = V3FeatureCache(fin_root.as_posix(),dataset_stage='finetune',tables=target,
                              binding={'test_only':True,'fixture':'merged_vocabulary_finetune'})
        child.put('train',arrays,input_sha256='2'*64,split='train',sample_metadata={
            'dataset_name':'merged_internal_fixture','label_mode':'full_label','quality_tier':'high','stages':['finetune']})
        child.mark_complete(['train'])
        reader = FrozenFeatureReader((fin_root/'manifest.json').as_posix(),fixture_binding=child.binding)
        dataset = V3Dataset((fin_root/'manifest.json').as_posix(),stage='finetune',reader=reader)
        self.assertEqual(dataset.tables,target)
        self.assertEqual(dataset[0]['tokens'].tolist(),arrays['tokens'].tolist())
        self.assertEqual(dataset.manifest['vocab_size'],vocabulary_size(target['vocabulary']))

    def test_native_score_globals_custom_global_and_explicit_preroll(self):
        vocabulary = dict(self.tables['vocabulary']); vocabulary['BREATH'] = vocabulary_size(vocabulary)
        metadata = phoneme_metadata(vocabulary,['AP','SP','BREATH'],self.tables['merged_phoneme_groups'])
        tables = {**self.tables,'vocabulary':vocabulary,**metadata}
        model = _build(fixture_config('variance'),tables).eval()
        for language in tables['languages']:
            phone = 'aa' if language=='en' else 'a'
            score = {'schema_version':3,'speaker':'original','language':language,'pre_roll':.05,
                'notes':[{'midi':None,'duration':.05},{'midi':60,'duration':.1,'phonemes':[phone]},
                         {'midi':60,'duration':.05,'phonemes':['BREATH'],'vowel_index':0}]}
            plan = plan_score(score,model,model.config,vocabulary,tables['speakers'],tables['languages'],
                              global_phonemes=tables['global_phonemes'])
            self.assertEqual(plan.batch['tokens'][0].tolist(), [vocabulary['SP'], vocabulary['SP'],
                vocabulary[resolve_phoneme_key(language, phone)], vocabulary['BREATH']])
            self.assertEqual(plan.metadata['phonemes'], ['SP', 'SP', phone, 'BREATH'])
            self.assertEqual(plan.batch['mel2ph'][0].unique_consecutive().tolist(), [1, 2, 3, 4])
            self.assertEqual(plan.batch['language_id'].item(),tables['languages'][language])

    def test_local_gate_identity_includes_dictionary_content_and_excludes_models(self):
        root = self.root/'identity'
        (root/'dictionaries').mkdir(parents=True)
        (root/'checkpoints').mkdir()
        (root/'requirements.txt').write_text('fixture==1\n',encoding='utf-8')
        dictionary = root/'dictionaries/fixture.txt'
        dictionary.write_text('字\ta\n',encoding='utf-8')
        model = root/'checkpoints/external.onnx'; model.write_bytes(b'model-one')
        with patch('training.runner.PROJECT_ROOT',root):
            first = source_identity()
            model.write_bytes(b'model-two')
            self.assertEqual(first,source_identity())
            dictionary.write_text('字\tb\n',encoding='utf-8')
            self.assertNotEqual(first,source_identity())


if __name__ == '__main__':
    unittest.main()
