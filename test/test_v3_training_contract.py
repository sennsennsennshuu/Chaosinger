"""v3 训练标签/逐轴质量和冻结数据读取的负向门禁。"""
from copy import deepcopy
import unittest
import torch

from basics.config import Config
from training.physical_objective import supervised_objectives, _error, oral_trajectory_loss
from training.v3_data import FrameBatchSampler, collate_v3


class TrainingObjectiveTests(unittest.TestCase):
    def state_batch(self):
        mask=torch.tensor([[True,True,True,False]])
        batch={'frame_mask':mask,'state_target':torch.zeros(1,4,32),
            'state_weight':torch.ones(1,4,32),'oral_polarity':torch.zeros(1,4,4,dtype=torch.int64),
            'oral_polarity_weight':torch.ones(1,4,4),'tokens':torch.tensor([[1,2,0]]),
            'token_durations':torch.tensor([[2,1,0]])}
        state=torch.zeros(1,4,32,requires_grad=True)
        return Config(),batch,{'state':state}

    def test_unknown_nan_and_padding_have_exact_zero_gradients(self):
        p=torch.tensor([1.,float('nan'),float('nan')],requires_grad=True)
        target=torch.tensor([0.,float('nan'),float('nan')]);weight=torch.tensor([.25,0.,0.])
        loss=_error(p,target,weight)
        self.assertEqual(loss.item(),.5)
        loss.backward();torch.testing.assert_close(p.grad,torch.tensor([1.,0.,0.]),rtol=0,atol=0)

    def test_invalid_supported_targets_and_quality_are_rejected(self):
        for target,weight in (([float('nan')],[1.]),([0.],[-1.]),([0.],[float('nan')])):
            with self.subTest(target=target,weight=weight),self.assertRaises(ValueError):
                _error(torch.tensor([0.]),torch.tensor(target),torch.tensor(weight))

    def test_all_unknown_returns_connected_zero(self):
        p=torch.randn(1,4,4,requires_grad=True);target=torch.full_like(p,float('nan'))
        loss=oral_trajectory_loss(p,target,torch.zeros_like(p));loss.backward()
        self.assertEqual(loss.item(),0.)
        self.assertTrue(torch.equal(p.grad,torch.zeros_like(p)))

    def test_periodicity_has_separate_configured_weight(self):
        c,b,o=self.state_batch();b['state_weight'].zero_();b['state_weight'][0,0,6]=.3
        b['state_target'][0,0,6]=1.
        terms=supervised_objectives(o,b,c)
        self.assertEqual(terms['periodicity'].item(),.5)
        self.assertEqual(terms['voicing'].item(),0.)
        self.assertAlmostEqual(terms['total'].item(),.5*c.loss.periodicity)
        terms['total'].backward()
        self.assertEqual(torch.nonzero(o['state'].grad).tolist(),[[0,0,6]])

    def test_padding_and_unknown_polarity_do_not_become_labels(self):
        c,b,o=self.state_batch();b['state_weight'].zero_()
        b['oral_polarity_weight'].zero_();b['oral_polarity_weight'][0,0,0]=1.
        b['oral_polarity']=b['oral_polarity'].float();b['oral_polarity'][:]=float('nan')
        b['oral_polarity'][0,0,0]=1.
        logits=torch.zeros(1,4,4,3,requires_grad=True);o['oral_polarity_logits']=logits
        terms=supervised_objectives(o,b,c);terms['total'].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.equal(logits.grad[0,1:],torch.zeros_like(logits.grad[0,1:])))
        b['oral_polarity'][0,0,0]=2.
        with self.assertRaisesRegex(ValueError,r'-1/0/\+1'):supervised_objectives(o,b,c)

    def test_duration_uses_nonpadding_tokens_and_real_token_mask(self):
        c,b,o=self.state_batch();b['token_mask']=torch.tensor([[True,False,True]])
        o['log_duration']=torch.zeros(1,3,requires_grad=True)
        b['token_durations']=torch.tensor([[2.,float('nan'),float('nan')]])
        terms=supervised_objectives(o,b,c);terms['total'].backward()
        self.assertNotEqual(o['log_duration'].grad[0,0].item(),0.)
        self.assertEqual(o['log_duration'].grad[0,1:].abs().sum().item(),0.)

    def test_acoustic_mel_and_macro_pair_masks_and_flow_single_weight(self):
        c,b,o=self.state_batch();c.task='acoustic'
        b['audio_frame_mask']=torch.tensor([[True,False,True,False]])
        b['mel']=torch.zeros(1,4,128);b['mel'][:,1]=float('nan')
        b['macro_env']=torch.zeros(1,4,12);b['macro_env'][:,1]=float('nan')
        b['macro_mask']=torch.ones(1,4,12,dtype=torch.bool)
        o['mel']=torch.zeros(1,4,128,requires_grad=True)
        o['macro_env']=torch.ones(1,4,12,requires_grad=True)
        c.loss.flow_start_step=0;c.loss.flow_warmup_steps=1
        o['flow_loss']=torch.tensor(3.,requires_grad=True)
        terms=supervised_objectives(o,b,c)
        self.assertEqual(terms['macro_difference'].item(),0.)
        self.assertAlmostEqual(terms['total'].item(),.5*c.loss.macro_envelope+3*c.loss.flow,places=6)
        terms['total'].backward()
        self.assertEqual(o['mel'].grad[:,1].abs().sum().item(),0.)
        self.assertEqual(o['macro_env'].grad[:,1].abs().sum().item(),0.)
        self.assertEqual(o['flow_loss'].grad.item(),c.loss.flow)

    def test_old_state_dimension_rejected(self):
        c,b,o=self.state_batch();o['state']=torch.zeros(1,4,19)
        with self.assertRaisesRegex(ValueError,'32'):supervised_objectives(o,b,c)


class TrainingSamplerTests(unittest.TestCase):
    def test_sharding_same_batch_count_no_duplicate_and_exact_restore(self):
        samplers=[FrameBatchSampler([3,4,5,7,8],10,1,3,rank=r,world_size=2) for r in range(2)]
        self.assertEqual(len(samplers[0]),len(samplers[1]))
        self.assertTrue(set(sum(list(samplers[0]),())).isdisjoint(set(sum(list(samplers[1]),()))))
        s=samplers[0];s.commit();state=s.state_dict()
        restored=FrameBatchSampler([3,4,5,7,8],10,1,3,rank=0,world_size=2)
        restored.load_state_dict(state);self.assertEqual(list(s),list(restored))
        for key in ('cursor','consumed_batches','plan_hash','world_size'):
            broken=deepcopy(state);broken[key]='bad'
            with self.subTest(key=key),self.assertRaises(ValueError):restored.load_state_dict(broken)
            self.assertEqual(restored.state_dict(),state)

    def test_collate_keeps_note_ids_and_masks_without_broadcasting(self):
        items=[{'uid':str(n),'note_id':torch.arange(n), 'macro_mask':torch.ones(n,12,dtype=torch.bool),
            'audio_frame_mask':torch.ones(n,dtype=torch.bool),'speaker_id':torch.tensor(0)} for n in (2,4)]
        batch=collate_v3(items)
        self.assertEqual(batch['note_id'].shape,(2,4))
        self.assertFalse(batch['audio_frame_mask'][0,2:].any())
        self.assertFalse(batch['macro_mask'][0,2:].any())
        self.assertEqual(batch['speaker_id'].shape,(2,))



class TrainingSourceIdentityTests(unittest.TestCase):
    def test_requirements_change_invalidates_acceptance_identity_only(self):
        """依赖清单改变必须重跑工程门禁，但不直接改变数学续训源码身份。"""
        from pathlib import Path
        from unittest.mock import patch
        from training import runner
        from utils.checkpoint import file_sha256
        requirements=runner.PROJECT_ROOT/'requirements.txt'
        self.assertTrue(requirements.is_file())
        acceptance=runner.source_identity()
        training=runner._training_identity()
        actual=file_sha256(requirements)
        replacement='0'*64 if actual!='0'*64 else '1'*64
        touched=[]
        def changed(path):
            path=Path(path)
            if path.resolve()==requirements.resolve():
                touched.append(path)
                return replacement
            return file_sha256(path)
        # 只替换依赖清单的读取摘要，不写真实 requirements，也不改主代理文件。
        with patch.object(runner,'file_sha256',side_effect=changed):
            self.assertNotEqual(acceptance,runner.source_identity())
            self.assertEqual(training,runner._training_identity())
        self.assertEqual(len(touched),1)
        self.assertEqual(file_sha256(requirements),actual)


if __name__=='__main__':unittest.main()
