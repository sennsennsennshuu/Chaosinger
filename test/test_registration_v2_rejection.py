"""raw身份/旧缓存/旧教师负测；只读写test内合成夹具，不扫描正式模型或数据。"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from basics.config import project_path,config_from_dict,load_config
from basics.controls import CATEGORIES,registration_control,registry,registry_hash
from modules.neural.model import NeuralSinger
from modules.neural.registration_contract import REGISTRATION_STATE_KEY
from test.test_registration_v2_fixtures import synthetic_batch
from test.test_registration_independent_v2 import config_v2
from training.acoustic_cache import CACHE_SCHEMA,AcousticCacheReader,_validate_arrays as validate_cache
from training.variance_state_anchor import (ANCHOR_SCHEMA,VarianceStateAnchorReader,
                                          _validate_arrays as validate_anchor,build_variance_anchor_binding)
from utils.checkpoint import _check_public_payload,stable_hash,CheckpointError
from utils.indexed_datasets import IndexedFeatureWriter


def payload_fixture():
    config=config_v2('variance')
    from modules.neural.split import VarianceSinger
    model=VarianceSinger(config,8,2,2)
    tables={'vocabulary':{'<pad>':0,'ja:a':1},'speakers':{'s':0},'languages':{'ja':0}}
    data={'scope':'synthetic_CPU_only'}
    metadata={'config':config.to_dict(),'config_hash':stable_hash(config.to_dict()),
        'registry':registry(),'registry_hash':registry_hash(),'registration_control':registration_control(),
        'vocabularies':tables,'vocabulary_hashes':{name:stable_hash(value) for name,value in tables.items()},
        'data':{**data,'fingerprint':stable_hash(data)}}
    return {'format_version':1,'kind':'training','step':1,'config':config.to_dict(),
        'registry_hash':registry_hash(),'metadata':metadata,'model':model.state_dict(),'ema':None,**tables}


class NewOnlyBoundaryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_raw_training_payload_rejects_missing_or_old_revision_before_normalization(self):
        payload=payload_fixture();_check_public_payload(payload)
        for revision in (None,1,True,'2'):
            old=deepcopy(payload)
            if revision is None:old['config']['model'].pop('registration_control_revision')
            else:old['config']['model']['registration_control_revision']=revision
            with patch('basics.config.config_from_dict',side_effect=AssertionError('禁止先normalize')) as normalized:
                with self.assertRaisesRegex(CheckpointError,'registration_control_revision'):_check_public_payload(old)
                normalized.assert_not_called()

    def test_saved_config_and_metadata_cannot_disagree(self):
        payload=payload_fixture()
        payload['metadata']['config']['model']['registration_control_revision']=1
        payload['metadata']['config_hash']=stable_hash(payload['metadata']['config'])
        with self.assertRaisesRegex(CheckpointError,'公共根键 config'):_check_public_payload(payload)

    def test_same_shape_old_weights_and_marker_tampering_are_rejected(self):
        model=NeuralSinger(config_v2(),8,2,2)
        for value in (None,torch.tensor(1,dtype=torch.int64),torch.tensor(2.)):
            state=deepcopy(model.state_dict())
            if value is None:state.pop(REGISTRATION_STATE_KEY)
            else:state[REGISTRATION_STATE_KEY]=value
            for strict in (True,False):
                with self.assertRaisesRegex(ValueError,'同形旧weights'):model.load_state_dict(state,strict=strict)
        payload=payload_fixture();payload['model'].pop(REGISTRATION_STATE_KEY)
        with self.assertRaisesRegex(ValueError,'同形旧weights'):_check_public_payload(payload)

    def test_old_teacher_and_anchor_parent_reject_raw_checkpoint(self):
        from training.acoustic_cache import _teacher_description
        with tempfile.TemporaryDirectory(dir='test',prefix='test_registration_v2_raw_') as temporary:
            root=Path(temporary).resolve().relative_to(project_path('.'))
            payload=payload_fixture();payload['config']['model'].pop('registration_control_revision')
            reference=root/'old_teacher.pt';torch.save(payload,reference)
            config=config_v2('acoustic');config.training.variance_checkpoint=reference.as_posix()
            with patch('training.acoustic_cache._collect_base',side_effect=AssertionError('不得读取数据')):
                with self.assertRaisesRegex(CheckpointError,'registration_control_revision'):
                    _teacher_description(config,{}, {})
                with self.assertRaisesRegex(CheckpointError,'registration_control_revision'):
                    build_variance_anchor_binding(reference.as_posix())

    def test_actual_hdf5_old_cache_schema_and_missing_contract_are_rejected(self):
        for schema,contract in (('chaosinger.acoustic_cache.v1',None),(CACHE_SCHEMA,None),
                                (CACHE_SCHEMA,{'version':'chaosinger.v2.registration.v1','encoding':'convex_weights_v1'})):
            with tempfile.TemporaryDirectory(dir='test',prefix='test_registration_v2_cache_') as temporary:
                path=Path(temporary)/'old.data'
                binding={'waveform':False}
                if contract is not None:binding['registration_control']=contract
                metadata={'schema':schema,'status':'ready','binding':binding,'binding_sha256':stable_hash(binding)}
                with IndexedFeatureWriter(path) as writer:
                    writer.set_text_attribute('acoustic_cache_metadata',json.dumps(metadata))
                with self.assertRaisesRegex(ValueError,'旧缓存|合同不兼容'):
                    AcousticCacheReader(path,{'registration_control':registration_control()}, {})

    def test_actual_hdf5_old_anchor_schema_and_missing_contract_are_rejected(self):
        for schema,contract in (('chaosinger.variance_state_anchor.v1',None),(ANCHOR_SCHEMA,None)):
            with tempfile.TemporaryDirectory(dir='test',prefix='test_registration_v2_anchor_') as temporary:
                path=Path(temporary).resolve().relative_to(project_path('.'))/'old.data'
                binding={'schema':schema,'state_dim':19,'categories':{key:list(value) for key,value in CATEGORIES.items()}}
                if contract is not None:binding['registration_control']=contract
                with IndexedFeatureWriter(path) as writer:
                    writer.set_text_attribute('variance_state_anchor_metadata',json.dumps({'binding':binding}))
                with VarianceStateAnchorReader(path,expected_registration_revision=2) as reader:
                    with self.assertRaisesRegex(ValueError,'旧anchors|合同不兼容'):_=reader.metadata

    def test_independent_state_arrays_accept_all_ones_and_zeroes_without_normalization(self):
        for strength in (0.,1.):
            frames=3;state=np.zeros((frames,19),np.float32);state[:,12:16]=strength;state[:,16]=1.
            sha='0'*64
            anchor={'state':state,'frame_mask':np.ones(frames,bool),'num_frames':np.asarray(frames,np.int64),
                    'record_sha256':np.frombuffer(bytes.fromhex(sha),dtype=np.uint8)}
            validate_anchor(anchor,frames,sha)
            cache={'state':state,'f0':np.full(frames,440.,np.float32),'f0_continuous':np.full(frames,440.,np.float32),
                   'voiced':np.ones(frames,bool),'voiced_logits':np.ones(frames,np.float32)}
            validate_cache(cache,frames,512,waveform=False)
            with self.assertRaises(ValueError):validate_anchor(anchor,frames,sha,registration_control_revision=1)
            with self.assertRaises(ValueError):validate_cache(cache,frames,512,waveform=False,registration_control_revision=1)

    def test_formal_variance_config_branch3_forward_backward(self):
        from modules.neural.split import VarianceSinger
        from modules.neural.split_objective import SplitObjective
        from preprocessing.periodicity import ARTICULATORY_NAMES
        values=load_config('configs/variance.yaml').to_dict()
        values['model'].update(hidden_size=32,num_heads=2,encoder_layers=1,state_layers=1,phonator_layers=1,flow_layers=1,
                               ffn_multiplier=2,kernel_size=3,dropout=0.)
        values['training'].update(device='cpu',precision='fp32')
        config=config_from_dict(values);self.assertEqual(config.model.variance_carrier_branch_revision,3)
        batch=synthetic_batch();shape=batch['frame_mask'].shape;count=len(ARTICULATORY_NAMES)
        batch.update(analysis_scores=torch.full((*shape,5),.7),analysis_masks=torch.ones(*shape,5,dtype=torch.bool),
            analysis_acoustic=torch.zeros(*shape,9),analysis_acoustic_valid=torch.ones(*shape,9,dtype=torch.bool),
            analysis_acoustic_quality=torch.ones(*shape,9),analysis_stable_vowel=torch.zeros(shape,dtype=torch.bool),
            analysis_articulation=torch.zeros(*shape,count),analysis_articulation_valid=torch.zeros(*shape,count,dtype=torch.bool),
            analysis_articulation_quality=torch.zeros(*shape,count))
        model=VarianceSinger(config,8,2,2).train();total,metrics=SplitObjective(config)(model(batch),batch,9000)
        self.assertTrue(torch.isfinite(total));total.backward()
        gradient=model.legacy_prior.registration.weight.grad
        self.assertTrue(torch.isfinite(gradient).all());self.assertTrue((gradient.abs().sum(-1)>0).all())
        self.assertEqual(config.loss.variance_state_anchor,0.)
        self.assertIsNone(config.training.variance_state_anchor_path)


if __name__=='__main__':unittest.main()
