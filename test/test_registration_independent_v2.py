"""独立声区CPU合同/梯度回归：合成张量，不读正式数据、不执行优化器更新。"""
from __future__ import annotations

import unittest
import numpy as np
import torch

from basics.config import Config, config_from_dict, load_config
from basics.controls import (encode_overrides, registration_control, registration_revision,
                             require_registration_compatible, registry_hash, neutral_state_values)
from modules.neural.model import NeuralSinger, state_code
from modules.neural.objective import NativeObjective
from modules.neural.registration_objective import bernoulli_kl_logits, bernoulli_anchor_loss
from test.test_registration_v2_fixtures import tiny_config, synthetic_batch


def config_v2(task='unified'):
    values = tiny_config().to_dict()
    values['task'] = task
    values['model']['registration_control_revision'] = 2
    values['loss']['objective_version'] = 3 if task == 'unified' else 4 if task == 'variance' else 5
    return config_from_dict(values)


class RegistrationIndependentChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(20261204)

    def test_revision_defaults_and_contract(self):
        self.assertEqual(Config().model.registration_control_revision, 2)
        self.assertEqual(config_from_dict({'model': {}}).model.registration_control_revision, 2)
        self.assertEqual(load_config('configs/base.yaml').model.registration_control_revision, 2)
        contract = registration_control(2)
        self.assertEqual(contract, {'version':'chaosinger.v2.registration.v2',
            'encoding':'independent_strengths_v1','order':['chest','head','mix','falsetto'],
            'state_indices':[12,13,14,15],'score_field':'registration_strengths','intermediate_values_allowed':True})
        with self.assertRaises(ValueError):
            config_from_dict({'model': {'registration_control_revision':1}})
        with self.assertRaises(ValueError):
            registry_hash(1)
        for old in (None,{'version':'chaosinger.v2.registration.v1','encoding':'convex_weights_v1'}):
            with self.assertRaisesRegex(ValueError,'不兼容'):
                require_registration_compatible(old,2)
        with self.assertRaises(ValueError):
            neutral_state_values(1)
        self.assertEqual(neutral_state_values(2)[12:16],[.5]*4)

    def test_score_zero_nan_and_independent_curves(self):
        values=encode_overrides({'registration_strengths':{'chest':1.,'head':1.,'mix':0.,'falsetto':float('nan')}},
                                5,.01,registration_control_revision=2)
        np.testing.assert_array_equal(values['registration_strengths'],[[1,1,0,0]]*5)
        np.testing.assert_array_equal(values['registration_mask'],[[1,1,1,0]]*5)
        curve=encode_overrides({'registration_strengths':{'head':[[0.,0.],[.04,1.]],
            'mix':[[0.,0.],[.02,float('nan')],[.04,1.]]}},5,.01,registration_control_revision=2)
        np.testing.assert_allclose(curve['registration_strengths'][:,1],[0,.25,.5,.75,1])
        np.testing.assert_array_equal(curve['registration_mask'][:,2],[1,0,0,0,1])
        for value in (0.,1.):
            all_axes=encode_overrides({'registration_strengths':[value]*4},2,.01,registration_control_revision=2)
            np.testing.assert_array_equal(all_axes['registration_strengths'],value)
            np.testing.assert_array_equal(all_axes['registration_mask'],1.)

    def test_score_rejects_wrong_contract_and_invalid_strengths(self):
        for value in (True,float('inf'),-.1,1.1,'0.5',None):
            with self.subTest(value=value),self.assertRaises(ValueError):
                encode_overrides({'registration_strengths':{'head':value}},2,.01,registration_control_revision=2)
        with self.assertRaises(ValueError):
            encode_overrides({'registration_weights':{'head':1.}},2,.01,registration_control_revision=2)
        with self.assertRaises(ValueError):
            encode_overrides({'registration_strengths':{'head':1.}},2,.01,registration_control_revision=1)

    def test_sigmoid_has_diagonal_jacobian_and_onset_stays_softmax(self):
        logits=torch.tensor([[[1.,2.,-1.,-.5]]],requires_grad=True)
        distribution={'mean':torch.zeros(1,1,12),'logstd':torch.zeros(1,1,12),
                      'registration_logits':logits,'onset_logits':torch.tensor([[[1.,2.,3.]]])}
        result=state_code(distribution,registration_control_revision=2)
        for index in range(4):
            gradient=torch.autograd.grad(result[...,12+index],logits,retain_graph=True)[0][0,0]
            self.assertGreater(float(gradient[index]),0.)
            self.assertEqual(int(gradient.ne(0).sum()),1)
        torch.testing.assert_close(result[...,16:].sum(-1),torch.ones(1,1))
        with self.assertRaises(ValueError):
            state_code(distribution,registration_control_revision=1)
        torch.testing.assert_close(state_code(distribution)[...,12:16],logits.sigmoid())
        self.assertGreater(float(result[...,12:16].sum().detach()),1.)

    def test_axis_override_keeps_automatic_axes_and_padding(self):
        model=NeuralSinger(config_v2(),8,2,2).eval()
        code=torch.randn(2,5,19);code[...,12:16]=torch.rand(2,5,4)
        target=torch.ones(2,5,4);target[...,2]=0.
        mask=torch.zeros_like(target);mask[...,0]=1;mask[...,2]=1
        result=model._override(code,{'registration_strengths':target,'registration_mask':mask})
        torch.testing.assert_close(result[...,12],torch.ones(2,5))
        torch.testing.assert_close(result[...,14],torch.zeros(2,5))
        torch.testing.assert_close(result[...,13],code[...,13],rtol=0,atol=0)
        torch.testing.assert_close(result[...,15],code[...,15],rtol=0,atol=0)
        for value in (0.,1.):
            result=model._override(code,{'registration_strengths':torch.full_like(target,value),
                                        'registration_mask':torch.ones_like(mask)})
            torch.testing.assert_close(result[...,12:16],torch.full_like(target,value))
        for bad_mask in (torch.ones(2,5),torch.full_like(mask,float('nan')),torch.full_like(mask,.5)):
            with self.assertRaises(ValueError):
                model._override(code,{'registration_strengths':target,'registration_mask':bad_mask})
        with self.assertRaises(ValueError):
            model._override(code,{'registration_strengths':torch.full_like(target,float('nan')),'registration_mask':mask})

    def test_bernoulli_kl_complement_and_mask_gradients(self):
        q=torch.tensor([[[2.,-2.,3.,-3.]]],requires_grad=True)
        p=torch.zeros_like(q,requires_grad=True)
        actual=bernoulli_kl_logits(q,p)
        expected=torch.distributions.kl_divergence(torch.distributions.Bernoulli(logits=q),
                                                 torch.distributions.Bernoulli(logits=p))
        torch.testing.assert_close(actual,expected)
        target=torch.tensor([[[1.,0.,1.,0.]]]);mask=torch.tensor([[[1.,1.,0.,0.]]])
        loss=bernoulli_anchor_loss(p,target,mask);loss.backward()
        self.assertLess(float(p.grad[...,0]),0.)
        self.assertGreater(float(p.grad[...,1]),0.)
        torch.testing.assert_close(p.grad[...,2:],torch.zeros(1,1,2))

    def test_real_unified_forward_backward_all_four_axes(self):
        config=config_v2();batch=synthetic_batch();model=NeuralSinger(config,8,2,2).train()
        output=model(batch,sample_posterior=False,compute_flow=True)
        total,metrics=NativeObjective(config)(output,batch,9000)
        self.assertTrue(torch.isfinite(total))
        self.assertIn('kl_registration_independent',metrics)
        total.backward()
        for name in ('prior.registration.weight','posterior.registration.weight'):
            gradient=dict(model.named_parameters())[name].grad
            self.assertTrue(torch.isfinite(gradient).all(),name)
            self.assertTrue((gradient.abs().sum(-1)>0).all(),name)
        self.assertTrue(all(not item.requires_grad for item in metrics.values()))

    def test_real_variance_forward_backward_and_independent_anchor(self):
        from modules.neural.split import VarianceSinger
        from modules.neural.split_objective import SplitObjective
        batch=synthetic_batch()
        shape=batch['frame_mask'].shape
        batch.update(analysis_scores=torch.full((*shape,5),.7),analysis_masks=torch.ones((*shape,5),dtype=torch.bool),
            analysis_acoustic=torch.zeros(*shape,9),analysis_acoustic_valid=torch.ones(*shape,9,dtype=torch.bool),
            analysis_acoustic_quality=torch.ones(*shape,9))
        config=config_v2('variance');model=VarianceSinger(config,8,2,2).train()
        output=model(batch)
        total,metrics=SplitObjective(config)(output,batch,9000)
        total.backward()
        gradient=model.prior.registration.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue((gradient.abs().sum(-1)>0).all())
        self.assertTrue(torch.isfinite(total))
        # 显式新教师锚使用Bernoulli一致性，多轴满值/零都是合法软目标。
        model.zero_grad(set_to_none=True);config.loss.variance_state_anchor=1.
        anchor=output['state'].detach().clone();anchor[...,12:16]=torch.tensor([1.,1.,0.,0.])
        batch.update(variance_state_anchor=anchor,registration_control=registration_control(),
                     registration_anchor_mask=batch['frame_mask'][...,None].expand(-1,-1,4).float())
        total,metrics=SplitObjective(config)(model(batch),batch,9000)
        self.assertIn('registration_anchor_consistency',metrics)
        total.backward();self.assertTrue(torch.isfinite(model.prior.registration.weight.grad).all())
        batch.pop('registration_control')
        with self.assertRaisesRegex(ValueError,'合同不兼容'):
            SplitObjective(config)(model(batch),batch,9000)

    def test_real_acoustic_forward_backward_and_new_teacher_gate(self):
        from modules.neural.split import AcousticSinger,VarianceSinger
        from modules.neural.split_objective import SplitObjective
        from training.split_data import teacher_conditions
        from training.acoustic_cache import CachedVarianceConditions
        from training.identity_state_dropout import apply_identity_state_dropout
        batch=synthetic_batch();config=config_v2('acoustic')
        model=AcousticSinger(config,8,2,2).train()
        teacher=VarianceSinger(config_v2('variance'),8,2,2).eval()
        f0,voiced,state,_,_=teacher_conditions(model,batch,teacher,0)
        batch.update(condition_f0=f0,condition_voiced=voiced,condition_state=state)
        output=model(batch,compute_flow=True)
        total,metrics=SplitObjective(config)(output,batch,9000);total.backward()
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(model.mel.weight.grad).all())
        changed=apply_identity_state_dropout(batch,probability=1.,seed=1,rank=0,seen_microbatches=0,
                                             registration_control_revision=2)
        torch.testing.assert_close(changed['condition_state'][...,12:16][batch['frame_mask']],
                                   torch.full((int(batch['frame_mask'].sum()),4),.5))
        with self.assertRaisesRegex(ValueError,'合同不兼容'):
            CachedVarianceConditions({'teacher':{'voicing_logit_threshold':0.}})
        teacher.config.model.registration_control_revision=1
        with self.assertRaisesRegex(ValueError,'合同不兼容'):
            teacher_conditions(model,batch,teacher,0)

    def test_raw_audio_identity_is_separate_from_state_identity(self):
        from basics.controls import feature_registry_hash
        self.assertEqual(feature_registry_hash(),'a22c4c60508cd7bdfa22a66df0e31b55e5c9500bfd1d023d263cb154a54b647f')
        self.assertNotEqual(feature_registry_hash(),registry_hash())

    def test_native_score_uses_nan_only_before_graph(self):
        from inference.native_score import plan_score
        config=config_v2('variance')
        from modules.neural.split import VarianceSinger
        model=VarianceSinger(config,4,1,1).eval()
        score={'schema_version':2,'speaker':'s','language':'ja','notes':[{'midi':69,'duration':.2,'phonemes':['a']}],
            'controls':{'registration_strengths':{'chest':1.,'head':float('nan'),'mix':0.,'falsetto':1.}}}
        plan=plan_score(score,model,config,{'<pad>':0,'ja:a':1,'ja:k':2,'ja:SP':3},{'s':0},{'ja':0},torch.device('cpu'))
        self.assertTrue(torch.isfinite(plan.overrides['registration_strengths']).all())
        import json
        json.dumps(plan.metadata,allow_nan=False)
        self.assertIsNone(plan.metadata['controls_requested']['registration_strengths']['head'])
        expected=torch.tensor([1.,0.,1.,1.]).expand_as(plan.overrides['registration_mask'])
        torch.testing.assert_close(plan.overrides['registration_mask'],expected)
        with torch.inference_mode():
            output=model.infer(plan.batch,plan.overrides)
        torch.testing.assert_close(output['state'][...,12],torch.ones_like(output['f0']))
        torch.testing.assert_close(output['state'][...,14],torch.zeros_like(output['f0']))
        torch.testing.assert_close(output['state'][...,15],torch.ones_like(output['f0']))


if __name__=='__main__':
    unittest.main()
