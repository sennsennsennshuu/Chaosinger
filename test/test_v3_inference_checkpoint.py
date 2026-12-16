"""唯一v3根检查点格式门禁；注入loader隔离小fixture，不放松正式768d结构检查。"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4
import torch

from basics.config import config_fingerprint,load_config
from basics.contract import CONTRACT_BUFFER,contract
from inference.native import read_inference_checkpoint
from deployment.speakers import validate_deployment_tables


class CheckpointRootTests(unittest.TestCase):
    def setUp(self):
        self.root=Path('artifacts')/('test_v3_inference_checkpoint_'+uuid4().hex)
        self.root.mkdir(parents=True)
        self.path=self.root/'loader_fixture.bin'
        self.path.write_bytes(b'loader-patched-unit-fixture; not-a-real-checkpoint')
        config=load_config('configs/variance.yaml')
        self.payload={'schema_version':3,'interface':'chaosinger.v3.checkpoint.v1',
            'task':'variance','step':1,'config':config.to_dict(),
            'config_hash':config_fingerprint(config),'state_contract':contract(),
            'tables':{'vocabulary':{'<pad>':0,'AP':1,'SP':2,'zh:a':3},'speakers':{'s':0},'languages':{'zh':0}},
            'model':{CONTRACT_BUFFER:torch.tensor(3,dtype=torch.int64)},'ema':None}
        self.payload['tables']=validate_deployment_tables(self.payload['tables'])

    def tearDown(self):
        shutil.rmtree(self.root)

    def read(self,payload):
        with patch('utils.checkpoint.read_checkpoint',return_value=payload):
            return read_inference_checkpoint(self.path.as_posix())

    def test_index_binds_pt_not_json(self):
        # 转音头和解码器以实际 PT 的内容作为身份，latest.json 改排版不能使二者失效。
        import hashlib
        import json
        pt = self.path.with_suffix('.pt')
        pt.write_bytes(self.path.read_bytes())
        sha = hashlib.sha256(pt.read_bytes()).hexdigest()
        ref = self.root / 'latest.json'
        info = dict(schema_version=3, step=1, checkpoint=pt.name, sha256=sha)
        ref.write_text(json.dumps(info), encoding='utf-8')
        with patch('utils.checkpoint.read_checkpoint', return_value=self.payload) as loader:
            result = read_inference_checkpoint(ref.as_posix())
            loader.assert_called_once_with(pt.as_posix())
            self.assertEqual(result['checkpoint_sha256'], sha)
            info['step'] = 2
            ref.write_text(json.dumps(info), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '索引步数'):
                read_inference_checkpoint(ref.as_posix())

    def test_valid_root_hash_contract_and_tables_accepted_before_model_build(self):
        observed=self.read(self.payload)
        self.assertEqual(observed['resolved_config'].model.hidden_size,768)
        self.assertEqual(observed['vocabulary'],{'<pad>':0,'AP':1,'SP':2,'zh:a':3})

    def test_missing_or_inconsistent_phoneme_metadata_is_rejected(self):
        for field in ('vocab_size','global_phonemes','merged_phoneme_groups','dictionary_sha256'):
            bad=deepcopy(self.payload);bad['tables'].pop(field)
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'词表元数据'):
                self.read(bad)
        bad=deepcopy(self.payload);bad['tables']['vocab_size']+=1
        with self.assertRaisesRegex(ValueError,'vocab_size'):
            self.read(bad)

    def test_uppercase_padding_and_undeclared_global_are_rejected(self):
        bad=deepcopy(self.payload)
        bad['tables']['vocabulary']['<PAD>']=bad['tables']['vocabulary'].pop('<pad>')
        with self.assertRaisesRegex(ValueError,'pad'):
            self.read(bad)
        bad=deepcopy(self.payload)
        bad['tables']['vocabulary']['UNDECLARED']=bad['tables']['vocab_size']
        bad['tables']['vocab_size']+=1
        with self.assertRaises(ValueError):
            self.read(bad)

    def test_corrupt_or_missing_root_config_hash_rejected(self):
        for value in (None,'0'*64):
            bad=deepcopy(self.payload)
            bad['config_hash']=value
            # 旧位置即使正确也不得成为根字段的替代来源。
            bad['metadata']={'config_hash':self.payload['config_hash'],'state_contract':contract()}
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'config_hash'):
                self.read(bad)

    def test_mel_normalization_tampering_rejected_by_root_hash(self):
        for name,value in (('mel_mean',-2.),('mel_std',1.5)):
            bad=deepcopy(self.payload)
            bad['config']['model'][name]=value
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,'config_hash'):
                self.read(bad)

    def test_missing_old_dim_or_reordered_root_contract_rejected(self):
        variants=[]
        missing=deepcopy(self.payload)
        missing.pop('state_contract')
        missing['metadata']={'state_contract':contract()}
        variants.append(missing)
        bad_dim=deepcopy(self.payload)
        bad_dim['state_contract']['state_dim']=19
        variants.append(bad_dim)
        reordered=deepcopy(self.payload)
        reordered['state_contract']['fields'][0],reordered['state_contract']['fields'][1]=(
            reordered['state_contract']['fields'][1],reordered['state_contract']['fields'][0])
        variants.append(reordered)
        for index,payload in enumerate(variants):
            with self.subTest(index=index),self.assertRaises(ValueError):
                self.read(payload)

    def test_tables_and_task_not_loaded_from_old_metadata(self):
        bad=deepcopy(self.payload)
        bad['metadata']={'vocabularies':bad.pop('tables')}
        with self.assertRaisesRegex(ValueError,'tables'):
            self.read(bad)
        bad=deepcopy(self.payload)
        bad['task']='acoustic'
        with self.assertRaisesRegex(ValueError,'task'):
            self.read(bad)


if __name__=='__main__':
    unittest.main()
