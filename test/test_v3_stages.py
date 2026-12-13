"""双阶段默认缓存路径、CLI 优先级与完整标签缓存读取回归；不构造训练器。"""
from __future__ import annotations

from copy import deepcopy
import contextlib
import inspect
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from basics.config import Config
from preprocessing.pipeline import main as binarize_main, prepare_registered
from preprocessing.v3_cache import V3FeatureCache, FrozenFeatureReader
from training.transfer import configure_stage
from training.v3_data import V3Dataset
from test.test_v3_preprocessing import fixture_arrays, TABLES


class StageDefaultTests(unittest.TestCase):
    def test_official_prepared_and_checkpoint_paths_follow_both_stage_directions(self):
        for task in ('variance', 'acoustic'):
            for prepared in ('artifacts/data', 'artifacts/data/pretrain', 'artifacts/data/finetune'):
                with self.subTest(task=task, prepared=prepared):
                    config = Config(task=task)
                    config.training.prepared_dir = prepared
                    config.training.output_dir = f'artifacts/checkpoints/{task}/pretrain'
                    for stage in ('finetune', 'pretrain', 'finetune'):
                        self.assertIs(configure_stage(config, stage), config)
                        self.assertEqual(config.training.prepared_dir, f'data/binary/{stage}')
                        self.assertEqual(config.training.output_dir, f'artifacts/checkpoints/{task}/{stage}')
                        expected_lr = getattr(config.training, f'{stage}_learning_rate')
                        self.assertEqual(config.training.learning_rate, expected_lr)

    def test_custom_paths_are_preserved(self):
        config = Config()
        config.training.prepared_dir = 'artifacts/custom_dataset/finetune'
        config.training.output_dir = 'artifacts/custom_checkpoints'
        for stage in ('finetune', 'pretrain'):
            configure_stage(config, stage)
            self.assertEqual(config.training.prepared_dir, 'artifacts/custom_dataset/finetune')
            self.assertEqual(config.training.output_dir, 'artifacts/custom_checkpoints')

    def test_binarize_cli_stage_defaults_custom_output_and_python_default(self):
        # 仅替换耗时准备入口；真实 argparse 与阶段/tables-dir 门槛仍完整执行。
        for stage in ('pretrain', 'finetune'):
            args = ['--stage', stage]
            if stage == 'finetune':
                args += ['--tables-dir', 'artifacts/parent_pretrain']
            for explicit in (None, 'artifacts/explicit_cache'):
                command = args if explicit is None else args + ['--output', explicit]
                with self.subTest(stage=stage, explicit=explicit), contextlib.redirect_stdout(io.StringIO()):
                    with mock.patch('preprocessing.pipeline.prepare_registered', return_value={}) as prepare:
                        binarize_main(command)
                    self.assertEqual(prepare.call_args.kwargs['output_dir'], explicit or f'data/binary/{stage}')
                    self.assertEqual(prepare.call_args.kwargs['stage'], stage)
        self.assertEqual(inspect.signature(prepare_registered).parameters['output_dir'].default,
                         'artifacts/v3_features')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            binarize_main(['--stage', 'finetune'])

    def test_training_cli_explicit_manifest_keeps_priority(self):
        from scripts import train
        for stage in ('pretrain', 'finetune'):
            config = Config(task='variance')
            with mock.patch.object(train, 'load_config', return_value=config), contextlib.redirect_stdout(io.StringIO()):
                with mock.patch.object(train, 'run_training', return_value={}) as run:
                    train.main(['--config', 'configs/variance.yaml', '--stage', stage,
                                '--manifest', 'artifacts/explicit/manifest.json'])
            self.assertEqual(config.training.prepared_dir, f'data/binary/{stage}')
            self.assertEqual(run.call_args.kwargs['manifest'], 'artifacts/explicit/manifest.json')

    def test_finetune_cache_consumers_refuse_auto_even_under_test_only(self):
        parent = Path('artifacts/test_stage_modes')
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as directory:
            root = Path(directory).resolve().relative_to(Path.cwd())
            cache = V3FeatureCache(root.as_posix(), dataset_stage='finetune', tables=TABLES,
                                   binding={'test_only': True})
            cache.put('full', fixture_arrays(), input_sha256='a' * 64)
            cache.mark_complete(['full'])
            reader = FrozenFeatureReader(cache.path.relative_to(Path.cwd()).as_posix(),
                                         fixture_binding=cache.binding)
            path = (root / 'manifest.json').as_posix()
            self.assertEqual(len(V3Dataset(path, stage='finetune', reader=reader)), 1)
            poisoned = deepcopy(reader.entries[0])
            poisoned['label_mode'] = 'auto_vocal2midi2'
            with self.assertRaisesRegex(ValueError, 'full_label'):
                cache.put('bad', fixture_arrays(), input_sha256='b' * 64, sample_metadata=poisoned)
            # 模拟被篡改的冻结条目；即使索引和 payload 自身有效，训练消费者也必须复查标签模式。
            forged = SimpleNamespace(path=reader.path, manifest=reader.manifest, entries=[poisoned])
            with self.assertRaisesRegex(ValueError, 'full_label'):
                V3Dataset(path, stage='finetune', reader=forged)


if __name__ == '__main__':
    unittest.main(verbosity=2)
