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



class CoupledGradientProbe(torch.nn.Module):
    """真实小 ACO + PC-NSF 的 DDP 目标包装，返回所有实际参与梯度的损失。"""
    def __init__(self, model, config, vocoder, rank):
        super().__init__()
        self.model = model
        self.config, self.vocoder, self.rank = config, vocoder, rank

    def forward(self, batch):
        from training.waveform_training import coupled_waveform_objectives

        return coupled_waveform_objectives(self.model, self.model(batch), batch,
            self.config, self.vocoder, 5, rank=self.rank, sample_sequence=11, distributed=True)


def coupled_gradient_comparison(rank, root):
    """两个真实 Gloo rank 实际 K=2/1，逐参数比较集中式全球句均值梯度。"""
    from basics.config import ModelConfig
    from modules.neural.split import AcousticSinger
    from modules.neural.acoustic_waveform import FrozenVocoder
    from training.waveform_training import coupled_waveform_objectives
    from test.test_v3_coupled_endpoint import enabled_config, example

    config = enabled_config()
    config.model = ModelConfig(hidden_size=16, num_heads=2, encoder_layers=1,
        state_layers=1, phonator_layers=1, flow_layers=1, dropout=0., drop_path_rate=0.,
        gradient_checkpointing=True)
    config.training.oral_gain_probability = 0.
    # 本例独立验证不等 K 的全球句均值梯度，参考图与各 rank 必须使用同一确定性条件。
    # 不同 B 会改变 jitter 的逐样本抽样及随机流；仅此夹具显式关闭 jitter，原容差不变。
    config.training.aco_state_jitter_std_min = config.training.aco_state_jitter_std_max = 0.
    torch.manual_seed(716)
    model = AcousticSinger(config, 8, 1, 1).cpu().train()
    reference = AcousticSinger(config, 8, 1, 1).cpu().train()
    reference.load_state_dict(model.state_dict())
    vocoder = FrozenVocoder(Path(config.vocoder_checkpoint)).cpu()
    wrapped = torch.nn.parallel.DistributedDataParallel(CoupledGradientProbe(model, config, vocoder, rank),
        broadcast_buffers=False, find_unused_parameters=True)
    # 所有进程使用同一份显式输入，各 rank 的选句/噪声仍使用自己的 rank 寻址。
    torch.manual_seed(819)
    batches = [example(config, batch_size=2), example(config, batch_size=1)]
    comparisons = []
    for wave, flow in ((2, 2), (2, 1), (1, 2)):
        config.training.waveform_samples, config.training.flow_endpoint_samples = wave, flow
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        actual = wrapped(batches[rank])
        actual['total'].backward()
        # 集中式参考不调用 collective，也不做 rank 均值；每项目独立按实际 K 加权。
        local = [coupled_waveform_objectives(reference, reference(batch), batch, config, vocoder,
            5, rank=source_rank, sample_sequence=11, distributed=False)
            for source_rank, batch in enumerate(batches)]
        expected = reference.mel.weight.sum() * 0
        for name in local[0]:
            if name == 'total':
                continue
            requested = flow if name == 'flow_endpoint' else wave
            counts = [min(requested, batch['frame_mask'].shape[0]) for batch in batches]
            expected = expected + sum(values[name] * count / sum(counts)
                for values, count in zip(local, counts))
        expected.backward()
        checked = 0
        reference_parameters = dict(reference.named_parameters())
        for name, parameter in model.named_parameters():
            target = reference_parameters[name].grad
            if target is None:
                if parameter.grad is not None:
                    raise AssertionError('DDP 意外为未参与的参数生成梯度：' + name)
                continue
            torch.testing.assert_close(parameter.grad, target, atol=3.e-6, rtol=3.e-4,
                msg=lambda message: name + ': ' + message)
            checked += 1
        for name in ('mel.weight', 'flow.output.weight', 'source_filter.weight'):
            grad = dict(model.named_parameters())[name].grad
            if grad is None or not torch.isfinite(grad).all() or grad.abs().sum() <= 0:
                raise AssertionError('真实 DDP 全球句均值梯度无效：' + name)
        comparisons.append({'waveform_samples': wave, 'flow_endpoint_samples': flow,
            'rank_batch_sizes': [2, 1], 'parameters_compared': checked,
            'matches_centralized_global_phrase_mean': True})
    atomic_json(root / f'global_gradient_rank{rank}.json', {'passed': True, 'comparisons': comparisons})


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
        if scenario == 'global_mean':
            coupled_gradient_comparison(rank, root)
            atomic_json(root / (scenario + f'_rank{rank}.json'), {'passed': True, 'rank': rank})
            return
        def config(name):
            c=small_config(root/name, 'acoustic' if scenario in ('resume_acoustic', 'no_window', 'objective_failure') else 'variance');c.training.devices=2
            if scenario in ('resume_acoustic', 'no_window', 'objective_failure'):
                # 每个 rank 实际取两句且 K=2，不能只在 B=1 上验证 DDP 的安全退化。
                c.training.variance_checkpoint = (root / 'teacher/latest.json').as_posix()
                c.training.max_batch_size = 2
                c.training.max_batch_frames = 50000
                c.training.waveform_samples = c.training.flow_endpoint_samples = 2
                c.training.oral_gain_probability = 1.
                c.loss.waveform_start_step = c.loss.flow_endpoint_start_step = 0
                c.loss.waveform_warmup_steps = c.loss.flow_endpoint_warmup_steps = 1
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
        elif scenario in ('no_window', 'objective_failure'):
            trainer = fixture_trainer(config('rank_local_failure'), manifest, engineering=True)
            if scenario == 'no_window':
                from training.waveform_training import choose_windows

                def reject_one_rank(mask, config, step, **kwargs):
                    if rank == 1:
                        # 真实执行候选检查：安全连续窗不足，而非直接抛出假错误。
                        mask = torch.zeros_like(mask)
                    return choose_windows(mask, config, step, **kwargs)
                context = patch('training.waveform_training.choose_windows', side_effect=reject_one_rank)
                expected_message = '连续有效波形窗'
            else:
                from training.physical_objective import supervised_objectives

                def reject_objective(*args, **kwargs):
                    if rank == 1:
                        raise ValueError('rank1 physical objective injected failure')
                    return supervised_objectives(*args, **kwargs)
                context = patch('training.runner.supervised_objectives', side_effect=reject_objective)
                expected_message = 'physical objective injected failure'
            with context:
                try:
                    trainer.run(steps=1)
                except (ValueError, RuntimeError) as error:
                    if expected_message not in str(error):
                        raise
                else:
                    raise AssertionError('单 rank 本地目标错误没有传播到全部 rank')
            if trainer.step != 0:
                raise AssertionError('失败训练竟提交了更新')
        elif scenario in ('resume','resume_acoustic'):
            from training.waveform_training import choose_windows

            baseline_plans, resumed_plans = [], []

            def recorder(records):
                def choose(mask, config, step, *, samples, rank=0, sample_sequence=0, phrase_mask=None):
                    plan = choose_windows(mask, config, step, samples=samples, rank=rank,
                        sample_sequence=sample_sequence, phrase_mask=phrase_mask)
                    if len(plan) != min(2, mask.shape[0]) or len({index for index, _, _ in plan}) != len(plan):
                        raise AssertionError('DDP coupled 抽样没有按实际批次裁剪或出现重复乐句')
                    records.append((step, rank, mask.shape[0], tuple(plan), sample_sequence))
                    return plan
                return choose

            with patch('training.waveform_training.choose_windows', side_effect=recorder(baseline_plans)):
                baseline = fixture_trainer(config('baseline'), manifest, engineering=True)
                baseline.run(steps=3)
            with patch('training.waveform_training.choose_windows', side_effect=recorder(resumed_plans)):
                first = fixture_trainer(config('resumed'), manifest, engineering=True)
                first.run(steps=2)
                trainer = fixture_trainer(config('resumed'), manifest, engineering=True)
                if trainer.step != 2:
                    raise AssertionError('没有自动恢复 step2')
                trainer.run(steps=1)
            if scenario == 'resume_acoustic':
                if baseline_plans != resumed_plans or not any(batch_size == 2 for _, _, batch_size, _, _ in baseline_plans):
                    raise AssertionError('DDP 多句采样序列没有在断点恢复后逐位重放')
                atomic_json(root / f'sampling_rank{rank}.json', {'passed': True, 'rank': rank,
                    'without_replacement': True, 'baseline': baseline_plans, 'resumed': resumed_plans})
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
        if scenario in ('resume_acoustic', 'no_window', 'objective_failure'):
            teacher=fixture_trainer(small_config(root/'teacher'),manifest,engineering=True)
            teacher.run(steps=1)
        with socket.socket() as endpoint:
            endpoint.bind(('127.0.0.1',0));port=endpoint.getsockname()[1]
        context=mp.get_context('spawn')
        processes=[context.Process(target=ddp_worker,args=(rank,str(root),manifest,scenario,port)) for rank in range(2)]
        for process in processes:process.start()
        deadline=time.monotonic()+180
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
        self.assertEqual(actual['config']['training']['waveform_samples'], 2)
        self.assertEqual(actual['config']['training']['flow_endpoint_samples'], 2)
        self.assertEqual([state['rank'] for state in actual['rank_states']], [0, 1])
        for rank in range(2):
            sampling = json.loads((root / f'sampling_rank{rank}.json').read_text(encoding='utf-8'))
            self.assertTrue(sampling['passed'])
            self.assertTrue(sampling['without_replacement'])
            self.assertEqual(sampling['baseline'], sampling['resumed'])
            self.assertTrue(any(row[2] == 2 and len(row[3]) == 2 for row in sampling['baseline']))

    def test_actual_K2_K1_real_pcnsf_gradients_match_global_phrase_mean(self):
        root = self.launch('global_mean')
        for rank in range(2):
            report = json.loads((root / f'global_gradient_rank{rank}.json').read_text(encoding='utf-8'))
            self.assertTrue(report['passed'])
            self.assertEqual(len(report['comparisons']), 3)
            self.assertTrue(all(row['matches_centralized_global_phrase_mean']
                and row['parameters_compared'] > 100 for row in report['comparisons']))

    def test_one_rank_without_safe_window_fails_every_rank_without_deadlock(self):
        self.launch('no_window')

    def test_one_rank_supervised_objective_failure_aligns_before_counts_collective(self):
        self.launch('objective_failure')

    def test_large_frame_budget_48_50000_ddp_shards_and_restore(self):
        """装箱达到真实 B=48，含极长句独占批；各 rank 无重复且恢复后计划完全相同。"""
        from training.v3_data import FrameBatchSampler

        lengths = [1000] * 384 + [25001, 49999]
        samplers = [FrameBatchSampler(lengths, 50000, 48, 712, rank=rank, world_size=2)
            for rank in range(2)]
        self.assertEqual(len(samplers[0]), len(samplers[1]))
        batches = [batch for sampler in samplers for batch in sampler]
        self.assertTrue(any(len(batch) == 48 for batch in batches))
        for batch in batches:
            self.assertLessEqual(len(batch), 48)
            self.assertLessEqual(len(batch) * max(lengths[index] for index in batch), 50000)
            if any(lengths[index] > 25000 for index in batch):
                self.assertEqual(len(batch), 1)
        indices = [set(index for batch in sampler for index in batch) for sampler in samplers]
        self.assertTrue(indices[0].isdisjoint(indices[1]))
        dropped = set(index for batch in samplers[0].dropped_batches for index in batch)
        self.assertEqual(indices[0] | indices[1] | dropped, set(range(len(lengths))))
        for rank, sampler in enumerate(samplers):
            sampler.commit()
            restored = FrameBatchSampler(lengths, 50000, 48, 712, rank=rank, world_size=2)
            restored.load_state_dict(sampler.state_dict())
            self.assertEqual(restored.state_dict(), sampler.state_dict())
            self.assertEqual(list(restored), list(sampler))
            for _ in list(sampler):
                sampler.commit()
                restored.commit()
            sampler.next_epoch()
            restored.next_epoch()
            self.assertEqual(restored.state_dict(), sampler.state_dict())
            self.assertEqual(list(restored), list(sampler))

    def test_construction_failure_releases_own_ddp_and_propagates(self):
        self.launch('construction')

    def test_rank0_validation_exception_propagates_without_hang(self):
        self.launch('failure')


if __name__=='__main__':unittest.main()
