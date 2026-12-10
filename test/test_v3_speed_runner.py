"""训练主循环提速专项：EMA时钟、教师裁批、编译原键及跨epoch精确恢复。

小结构仅作内部夹具；不改变两套正式结构，不启动正式语料长训。
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import torch
from basics.config import Config, PROJECT_ROOT, config_from_dict, load_config
from training.runner import Trainer
from utils.checkpoint import read_checkpoint
from test.test_v3_training_integration import small_config, make_cache, fixture_trainer, tree_equal


class CountingTeacher(torch.nn.Module):
    """按句独立的可审计教师，记录实际收到的句索引与帧数。"""
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, batch):
        self.calls.append(batch['uid'])
        return {'state': torch.full_like(batch['state_target'], .375),
                'f0': torch.full_like(batch['f0'], 246.),
                'voiced': torch.ones_like(batch['voiced'])}


def teacher_case():
    config = Config()
    config.training.teacher_hold_steps = 100
    owner = SimpleNamespace(teacher=CountingTeacher(), config=config,
        teacher_device=torch.device('cpu'), step=0, microbatch=0, rank=0)
    batch = {'frame_mask': torch.tensor([[1,1,1,1,0],[1,1,1,0,0],[1,1,1,1,1]],dtype=torch.bool),
        'state_target': torch.zeros(3,5,32), 'state_weight': torch.ones(3,5,32),
        'f0': torch.full((3,5),220.), 'voiced': torch.ones(3,5,dtype=torch.bool),
        'f0_mask': torch.ones(3,5,dtype=torch.bool), 'uid':['a','b','c']}
    batch['state_weight'][~batch['frame_mask']] = 0
    batch['f0_mask'][~batch['frame_mask']] = False
    return owner,batch


class SpeedRunnerTests(unittest.TestCase):
    def test_configuration_rejects_invalid_execution_modes(self):
        base=load_config().to_dict()
        for section,key,invalid in [('training','ema_update_every',0),
            ('training','ema_update_every',True),('training','ema_device','disk'),
            ('training','cache_verify_mode','none'),('training','compile','yes'),
            ('training','float32_matmul_precision','fast'),('model','gradient_checkpointing','all')]:
            values=deepcopy(base);values[section][key]=invalid
            with self.subTest(key=key,invalid=invalid), self.assertRaises((TypeError,ValueError)):
                config_from_dict(values)

    def test_ema_foreach_matches_serial_and_integer_copy(self):
        for interval in (1,3):
            model=torch.nn.Linear(7,3)
            model.register_buffer('clock',torch.tensor(0,dtype=torch.int64))
            c=Config();c.training.ema_update_every=interval
            owner=SimpleNamespace(model=model,config=c,ema_device=torch.device('cpu'),
                ema={k:v.detach().clone() for k,v in model.state_dict().items()},ema_updates=0)
            expected=deepcopy(owner.ema)
            Trainer._initialize_ema_groups(owner)
            for step in range(1,8):
                with torch.no_grad():
                    model.weight.add_(.031);model.bias.sub_(.019);model.clock.fill_(step)
                owner.step=step
                Trainer._update_ema(owner)
                if step%interval==0:
                    for name,value in model.state_dict().items():
                        if value.is_floating_point():expected[name].lerp_(value,1.-c.training.ema_decay**interval)
                        else:expected[name].copy_(value)
                tree_equal(self,expected,owner.ema)
                self.assertEqual(owner.ema_updates,step//interval)

    @unittest.skipUnless(torch.cuda.is_available(),'需要真实CUDA做EMA跨设备对照')
    def test_cuda_ema_stays_resident_and_matches_cpu(self):
        model=torch.nn.Linear(4,3).cuda()
        c=Config()
        owner=SimpleNamespace(model=model,config=c,ema_device=torch.device('cuda'),
            ema={k:v.detach().clone() for k,v in model.state_dict().items()},ema_updates=0)
        reference={k:v.cpu().clone() for k,v in owner.ema.items()}
        Trainer._initialize_ema_groups(owner)
        pointers={k:v.data_ptr() for k,v in owner.ema.items()}
        for step in range(1,4):
            with torch.no_grad(): model.weight.add_(.01)
            owner.step=step;Trainer._update_ema(owner)
            for name,value in model.state_dict().items():
                reference[name].lerp_(value.cpu(),1.-c.training.ema_decay)
                torch.testing.assert_close(owner.ema[name].cpu(),reference[name],rtol=0,atol=1.e-7)
                self.assertTrue(owner.ema[name].is_cuda)
                self.assertEqual(owner.ema[name].data_ptr(),pointers[name])

    def test_teacher_skips_full_gt_even_with_padding(self):
        owner,batch=teacher_case()
        result=Trainer.condition(owner,batch)
        self.assertEqual(owner.teacher.calls,[])
        self.assertIs(result['condition_state'],batch['state_target'])
        self.assertIs(result['condition_f0'],batch['f0'])

    def test_teacher_subset_keeps_readonly_context_and_matches_full_reference(self):
        owner,batch=teacher_case()
        batch['loss_frame_mask']=batch['frame_mask'].clone()
        batch['loss_frame_mask'][1,0]=False
        # 缺标签发生在只读前窗，也必须调用教师；不能只看目标句的监督掩码。
        batch['state_weight'][1,0,23]=0
        batch['f0_mask'][2,1]=False
        before=deepcopy(batch)
        result=Trainer.condition(owner,batch)
        self.assertEqual(owner.teacher.calls,[['b','c']])
        prediction=CountingTeacher()(batch)
        state=torch.where(batch['state_weight']>0,batch['state_target'],prediction['state'])
        f0=torch.where(batch['f0_mask'],batch['f0'],prediction['f0'])
        # padding从不参与条件/损失；只比较完整有效帧，不把旧padding占位当合同。
        torch.testing.assert_close(result['condition_state'][batch['frame_mask']],state[batch['frame_mask']],rtol=0,atol=0)
        torch.testing.assert_close(result['condition_f0'][batch['frame_mask']],f0[batch['frame_mask']],rtol=0,atol=0)
        tree_equal(self,before,batch)

    def test_teacher_validation_always_uses_deployable_prediction(self):
        owner,batch=teacher_case()
        result=Trainer.condition(owner,batch,validation=True)
        self.assertEqual(owner.teacher.calls,[['a','b','c']])
        self.assertTrue((result['condition_state']==.375).all())
        self.assertTrue((result['condition_f0']==246.).all())

    def test_compile_uses_original_parameter_keys_and_dynamic_callable(self):
        c=Config();c.training.compile=True
        model=torch.nn.Linear(4,3)
        owner=SimpleNamespace(model=model,config=c)
        keys=list(model.state_dict())
        compile_real=torch.compile
        def compile_eager(function,**options):
            self.assertTrue(options['dynamic'])
            return compile_real(function,backend='eager',**options)
        with patch('training.runner.torch.compile',side_effect=compile_eager) as compile_mock:
            Trainer._configure_training_execution(owner)
            x=torch.randn(2,4)
            torch.testing.assert_close(owner._model_forward(x),model(x),rtol=0,atol=0)
            owner._model_forward(x).sum().backward()
            self.assertEqual(compile_mock.call_count,1)
        self.assertEqual(list(model.state_dict()),keys)
        self.assertFalse(any('_orig_mod' in k for k in model.state_dict()))

    def test_persistent_workers_reuse_pids_and_interval_ema_resume_is_exact(self):
        root=Path('artifacts/training_speed_20261209/runner_tests')
        root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as name:
            base=Path(name).resolve().relative_to(PROJECT_ROOT)
            manifest=make_cache(base/'cache')
            configs=[small_config(base/part) for part in ('all','resume','inspect')]
            for c in configs:
                c.training.num_workers=2
                c.training.ema_update_every=3
            inspector=fixture_trainer(configs[2],manifest,engineering=True)
            try:
                loader=inspector._loader()
                iterator=iter(loader)
                pids=[worker.pid for worker in loader._iterator._workers]
                for unused in range(len(inspector.sampler)):
                    next(iterator);inspector.sampler.commit()
                inspector.sampler.next_epoch()
                self.assertIs(inspector._loader(),loader)
                second=iter(loader)
                self.assertEqual([worker.pid for worker in loader._iterator._workers],pids)
                next(second)
            finally:inspector.close()
            self.assertTrue(all(not worker.is_alive() for worker in loader._iterator._workers))
            all_trainer=fixture_trainer(configs[0],manifest,engineering=True)
            all_trainer.run(steps=4)
            first=fixture_trainer(configs[1],manifest,engineering=True)
            first.run(steps=2)
            saved=read_checkpoint(configs[1].training.output_dir+'/latest.json')
            self.assertEqual(saved['ema_updates'],0)
            self.assertTrue(all(v.device.type=='cpu' for v in saved['ema'].values()))
            resumed=fixture_trainer(configs[1],manifest,engineering=True)
            resumed.run(steps=2)
            expected=read_checkpoint(configs[0].training.output_dir+'/latest.json')
            actual=read_checkpoint(configs[1].training.output_dir+'/latest.json')
            for key in ('model','optimizer','ema','ema_updates','schedule','rank_states'):
                tree_equal(self,expected[key],actual[key],key)
            self.assertEqual(actual['ema_updates'],1)


if __name__=='__main__':
    unittest.main()
