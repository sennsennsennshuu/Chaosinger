"""正式CLI的任务/数据阶段隔离和跨阶段参数传递，不加载大模型。"""
from __future__ import annotations

import contextlib
import io
import unittest
from unittest.mock import patch

from scripts import train, train_pipeline


class TrainingCliTests(unittest.TestCase):
    def test_finetune_keeps_shared_clock_and_passes_teacher(self):
        with patch.object(train, 'run_training', return_value={'ok': True}) as run:
            with contextlib.redirect_stdout(io.StringIO()):
                train.main(['--config', 'configs/acoustic.yaml', '--stage', 'finetune',
                            '--init-checkpoint', 'artifacts/checkpoints/acoustic/pretrain/step_10000.pt',
                            '--target-speaker', 'Myun_normal', '--init-weights', 'model',
                            '--variance-checkpoint', 'artifacts/checkpoints/variance/finetune/step_10000.pt'])
            config = run.call_args.args[0]
            self.assertEqual(config.task, 'acoustic')
            self.assertEqual(config.training.dataset_stage, 'finetune')
            self.assertEqual(config.training.learning_rate, config.training.pretrain_learning_rate)
            self.assertEqual(config.training.warmup_steps, config.training.pretrain_warmup_steps)
            self.assertTrue(config.training.output_dir.endswith('/acoustic/finetune'))
            self.assertFalse(config.training.init_use_ema)
            self.assertEqual(config.training.target_speakers, ['Myun_normal'])
            self.assertEqual(run.call_args.kwargs['resume_explicit_fields'],
                             {'dataset_stage','init_checkpoint','init_use_ema','target_speakers'})

    def test_resume_preserves_explicit_flags_and_leaves_omitted_provenance_recoverable(self):
        with patch.object(train, 'run_training', return_value={'ok': True}) as run:
            with contextlib.redirect_stdout(io.StringIO()):
                train.main(['--config','configs/variance.yaml','--stage','finetune',
                            '--resume','artifacts/checkpoints/variance/finetune/latest.json'])
            self.assertEqual(run.call_args.kwargs['resume_explicit_fields'], {'dataset_stage'})
            with contextlib.redirect_stdout(io.StringIO()):
                train.main(['--config','configs/variance.yaml','--stage','finetune','--init-weights','ema',
                            '--resume','artifacts/checkpoints/variance/finetune/latest.json'])
            self.assertEqual(run.call_args.kwargs['resume_explicit_fields'], {'dataset_stage','init_use_ema'})

    def test_conflicting_initialization_cannot_start_training(self):
        with patch.object(train, 'run_training') as run:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train.main(['--config', 'configs/variance.yaml', '--stage', 'finetune',
                            '--resume', 'artifacts/current/latest.json',
                            '--init-checkpoint', 'artifacts/parent/step_10000.pt'])
            run.assert_not_called()

    def test_pipeline_keeps_task_and_learning_stage_independent(self):
        with patch.object(train_pipeline, 'train_main', return_value=0) as forward:
            train_pipeline.main(['--task', 'acoustic', '--stage', 'finetune',
                                 '--variance-checkpoint', 'artifacts/var.pt',
                                 '--init-checkpoint', 'artifacts/aco.pt', '--init-weights', 'ema',
                                 '--target-speaker', 'A', '--target-speaker', 'B'])
            args = forward.call_args.args[0]
            self.assertEqual(args[args.index('--config') + 1], 'configs/acoustic.yaml')
            self.assertEqual(args[args.index('--stage') + 1], 'finetune')
            self.assertEqual(args.count('--target-speaker'), 2)

    def test_pipeline_requires_explicit_teacher(self):
        with patch.object(train_pipeline, 'train_main') as run:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train_pipeline.main(['--task', 'acoustic', '--stage', 'pretrain'])
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
