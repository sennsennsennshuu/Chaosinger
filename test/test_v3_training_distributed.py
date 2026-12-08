"""真实双进程 CPU/Gloo 门禁：rank0 EMA验证、断点恢复和异常传播。"""
from datetime import timedelta
import json
import multiprocessing as mp
import os
import socket
from unittest.mock import patch
from pathlib import Path
import tempfile
import time
import traceback
import unittest

import torch

from basics.config import PROJECT_ROOT
from training.runner import Trainer
from utils.checkpoint import atomic_json, read_checkpoint
from test.test_v3_training_integration import ROOT, make_cache, small_config, tree_equal, fixture_trainer


def ddp_worker(rank, root, manifest, scenario, port):
    """独立进程真实初始化 Gloo，不能以 mock collective 替代分布式反向。"""
    root=Path(root)
    os.environ.update(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2')
    torch.set_num_threads(1)
    trainer=None
    try:
        if scenario != 'construction':
            torch.distributed.init_process_group('gloo',rank=rank,world_size=2,
                init_method=(PROJECT_ROOT/root/(scenario+'_store')).as_uri(),timeout=timedelta(seconds=40))
        else:
            os.environ.update(MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),USE_LIBUV='0')
        def config(name):
            c=small_config(root/name, 'acoustic' if scenario=='resume_acoustic' else 'variance');c.training.devices=2
            if scenario=='resume_acoustic':c.training.variance_checkpoint=(root/'teacher/latest.json').as_posix()
            c.training.validate_every=1;c.training.validation_cpu_threads=1;c.training.cpu_threads=1
            return c
        if scenario=='construction':
            from training.runner import _build
            def build(c,tables):
                if rank==0:raise ValueError('injected construction failure')
                return _build(c,tables)
            with patch('training.runner._build',side_effect=build):
                try:fixture_trainer(config('construct_failure'),manifest,engineering=True)
                except RuntimeError as error:
                    if 'injected construction failure' not in str(error):raise
                else:raise AssertionError('构造错误未传播')
            if torch.distributed.is_initialized():raise AssertionError('构造失败未销毁自有 DDP')
        elif scenario in ('resume','resume_acoustic'):
            baseline=fixture_trainer(config('baseline'),manifest,engineering=True)
            baseline.run(steps=3)
            first=fixture_trainer(config('resumed'),manifest,engineering=True)
            first.run(steps=2)
            trainer=fixture_trainer(config('resumed'),manifest,engineering=True)
            if trainer.step!=2:raise AssertionError('没有自动恢复 step2')
            trainer.run(steps=1)
        else:
            trainer=fixture_trainer(config('failure'),manifest,engineering=True)
            if rank==0:
                original=trainer.valid.__class__.__getitem__
                # 只在验证调用时注入失败；训练集继续保持真实数据读取。
                def injected(dataset,index):
                    if dataset is trainer.valid:raise ValueError('rank0 validation injected failure')
                    return original(dataset,index)
                trainer.valid.__class__.__getitem__=injected
            try:
                trainer.validate()
            except RuntimeError as error:
                if 'injected failure' not in str(error):raise
            else:
                raise AssertionError('rank0 验证异常没有广播给全部 rank')
        atomic_json(PROJECT_ROOT/root/(scenario+f'_rank{rank}.json'),{'passed':True,'rank':rank})
    except BaseException:
        atomic_json(PROJECT_ROOT/root/(scenario+f'_rank{rank}.json'),{'passed':False,'error':traceback.format_exc()})
        raise
    finally:
        if trainer is not None:trainer.close()
        if torch.distributed.is_initialized():torch.distributed.destroy_process_group()


class TrainingDistributedTests(unittest.TestCase):
    def launch(self,scenario):
        ROOT.mkdir(parents=True,exist_ok=True)
        folder=tempfile.TemporaryDirectory(prefix='ddp_',dir=ROOT)
        self.addCleanup(folder.cleanup)
        root=Path(folder.name).resolve().relative_to(PROJECT_ROOT)
        manifest=make_cache(root/'cache',train_count=4)
        if scenario=='resume_acoustic':
            teacher=fixture_trainer(small_config(root/'teacher'),manifest,engineering=True)
            teacher.run(steps=1)
        with socket.socket() as endpoint:
            endpoint.bind(('127.0.0.1',0));port=endpoint.getsockname()[1]
        context=mp.get_context('spawn')
        processes=[context.Process(target=ddp_worker,args=(rank,str(root),manifest,scenario,port)) for rank in range(2)]
        for process in processes:process.start()
        deadline=time.monotonic()+100
        try:
            while any(process.is_alive() for process in processes) and time.monotonic()<deadline:
                for process in processes:process.join(timeout=.2)
            hung=[process.pid for process in processes if process.is_alive()]
            self.assertEqual(hung,[],f'DDP hang，进程={hung}')
            for rank,process in enumerate(processes):
                path=root/(scenario+f'_rank{rank}.json')
                report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'error':'worker未提交结果'}
                self.assertEqual(process.exitcode,0,str(report))
                self.assertTrue(report['passed'],str(report))
        finally:
            for process in processes:
                if process.is_alive():process.terminate()
                process.join(timeout=5)
        return root

    def test_two_rank_train_rank0_validation_save_and_resume_exact(self):
        root=self.launch('resume')
        expected=read_checkpoint(root/'baseline/latest.json')
        actual=read_checkpoint(root/'resumed/latest.json')
        for key in ('model','optimizer','ema','schedule','rank_states'):
            tree_equal(self,expected[key],actual[key],key)
        report=json.loads((root/'resumed/validation_latest.json').read_text(encoding='utf-8'))
        self.assertEqual((report['step'],report['samples'],report['weights']),(3,1,'ema'))

    def test_acoustic_ddp_flow_endpoint_pcnsf_and_resume_exact(self):
        root=self.launch('resume_acoustic')
        expected=read_checkpoint(root/'baseline/latest.json')
        actual=read_checkpoint(root/'resumed/latest.json')
        for key in ('model','optimizer','ema','schedule','rank_states'):
            tree_equal(self,expected[key],actual[key],key)

    def test_construction_failure_releases_own_ddp_and_propagates(self):
        self.launch('construction')

    def test_rank0_validation_exception_propagates_without_hang(self):
        self.launch('failure')


if __name__=='__main__':unittest.main()
