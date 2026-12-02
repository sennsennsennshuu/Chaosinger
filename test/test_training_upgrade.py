"""训练升级的真实小模型集成：重训、迁移、永久点及统一TensorBoard。

所有音频和.data均为测试合成，不读取正式语料，不启动长时间训练。
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from basics.config import PROJECT_ROOT, config_from_dict
from test import test_indexed_training as indexed_fixture
from training.runner import TrainingRunner, JsonlLogger, run_training, _metric_values
from utils.checkpoint import CheckpointManager, read_checkpoint


class TrainingUpgradeChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        # 复用已经校验过的单.data夹具构造，避免维护第二套字段契约。
        self.fixture = indexed_fixture.IndexedTrainingChecks()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        prepared, _ = self.fixture._build('prepared', indexed=True)
        self.config = self.fixture._configuration(prepared)
        value = self.config.training
        value.output_dir = (self.fixture.root / 'run').as_posix()
        value.max_steps = 2
        value.warmup_steps = 0
        value.accumulate_grad_batches = 1
        value.max_batch_size = 1
        value.save_every = 1
        value.validate_every = 2
        value.log_every = 1
        value.tensorboard = False
        value.adaptive_resources = False
        value.devices = 1
        value.cpu_threads = 2
        self.config.model.gradient_checkpointing = False
        self.config.loss.flow = 0

    def train(self, config=None, **kwargs):
        with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            return run_training(config or self.config, **kwargs)

    def latest(self, config=None):
        return read_checkpoint((config or self.config).training.output_dir + '/latest.json')

    def test_optimizer_selection_and_new_resource_config_validation(self):
        default = config_from_dict({})
        self.assertEqual(default.training.optimizer_cls, 'modules.optimizer.muon.Muon_AdamW')
        legacy = config_from_dict({'optimizer_args': {'optimizer_cls': 'torch.optim.AdamW'}})
        self.assertEqual(legacy.training.optimizer_cls, 'torch.optim.AdamW')
        for values in ({'training': {'min_workers': 3, 'max_workers': 2}},
                       {'training': {'devices': True}},
                       {'training': {'resource_interval': 0}},
                       {'training': {'muon_args': {'nesterov': 1}}},
                       {'training': {'muon_args': {'momentum': 1}}},
                       {'training': {'optimizer_cls': 'torch.optim.Muon'}}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                config_from_dict(values)

    def test_batched_metric_reads_keep_values_and_nonfinite_checks(self):
        devices = ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']
        for device in devices:
            with self.subTest(device=device):
                total = torch.tensor(.1234567, device=device, requires_grad=True)
                metrics = {'float': total.detach(), 'integer': torch.tensor(1743, device=device),
                           'half': torch.tensor(.234, device=device, dtype=torch.float16)}
                expected = {name: float(tensor.item()) for name, tensor in metrics.items()}
                expected['runner_total'] = float(total.detach().item())
                self.assertEqual(_metric_values(total, metrics, backward=True), expected)
                with self.assertRaises(FloatingPointError):
                    _metric_values(total, {'bad': torch.tensor(float('nan'), device=device)}, backward=True)
                with self.assertRaisesRegex(FloatingPointError, 'bad_weight'):
                    TrainingRunner._check_finite_tensors(
                        [('good', total), ('bad_weight', total.new_tensor([float('inf')]))], '参数')

    def test_reset_reconstructs_model_slots_rng_and_archives_only_owned_files(self):
        self.train()
        original = self.latest()
        root = Path(self.config.training.output_dir)
        old_index = (root / 'latest.json').read_bytes()
        (root / 'my_notes.txt').write_text('用户附件保留', encoding='utf-8')
        observed = []
        consume = TrainingRunner._consume

        def inspect_first(runner, batch):
            if not observed:
                self.assertEqual(runner.progress['step'], 0)
                self.assertEqual(runner.scheduler.completed_steps, 0)
                self.assertEqual(runner.ema.updates, 0)
                self.assertEqual(runner.sampler.consumed_batches, 0)
                self.assertTrue(all(parameter.grad is None for parameter in runner.model.parameters()))
                # 只验证状态槽是新建，而不是借用相同seed最终相同掩盖旧优化器恢复。
                state = runner.optimizer.state_dict()
                self.assertFalse(state['state'])
                for child in state.get('optimizers', []):
                    self.assertFalse(child['state'])
                observed.append(True)
            return consume(runner, batch)

        with patch.object(TrainingRunner, '_consume', inspect_first):
            self.train(restart=True)
        self.assertEqual(observed, [True])
        archive = list((root / '.restarts').glob('*/previous/latest.json'))
        self.assertEqual(len(archive), 1)
        self.assertEqual(archive[0].read_bytes(), old_index)
        self.assertEqual((root / 'my_notes.txt').read_text(encoding='utf-8'), '用户附件保留')
        restarted = self.latest()
        for key, tensor in original['model'].items():
            self.assertTrue(torch.equal(tensor, restarted['model'][key]), key)

    def test_failed_reset_initialization_rolls_back_original_latest_and_config(self):
        self.train()
        root = Path(self.config.training.output_dir)
        before = {name: (root / name).read_bytes() for name in ('latest.json', 'config.yaml')}
        with patch.object(TrainingRunner, '_initialize', side_effect=RuntimeError('初始化故障探针')):
            with self.assertRaisesRegex(RuntimeError, '初始化故障探针'):
                self.train(restart=True)
        for name, content in before.items():
            self.assertEqual((root / name).read_bytes(), content)
        self.assertEqual(self.latest()['step'], 2)

    def test_dry_run_respects_freezing_and_reset_has_no_output_side_effect(self):
        self.config.training.freezing_enabled = True
        self.config.training.frozen_params = ['phone']
        report = run_training(self.config, dry_run=True, restart=True)
        self.assertFalse(report['optimizer_created'])
        self.assertEqual(report['optimizer_steps'], 0)
        self.assertGreater(report['transfer']['freezing']['frozen_numel'], 0)
        self.assertFalse(Path(self.config.training.output_dir).exists())

    def test_resource_close_failure_is_not_reported_as_success(self):
        close = JsonlLogger.close

        def failed_close(logger):
            close(logger)
            raise OSError('日志关闭故障探针')

        with patch.object(JsonlLogger, 'close', failed_close):
            with self.assertRaisesRegex(RuntimeError, '资源未完整关闭'):
                self.train()
        # 已成功提交的权重仍有效，文件锁也必须已经释放。
        self.assertEqual(self.latest()['step'], 2)
        from training.runner import _RunLock
        lock = _RunLock(Path(self.config.training.output_dir))
        lock.close()

    def test_new_gpu_execution_profile_is_audited_without_discarding_training_state(self):
        self.train()
        saved = self.latest()
        # 只变执行画像，模拟旧显卡；模型、配置、数据与拓扑都保持相同。
        saved['metadata']['execution']['cuda_name'] = 'previous device profile'
        state = saved['distributed_state']['ranks'][0]['resources']
        state['limits']['max_cpu_threads'] += 8
        manager = CheckpointManager(self.config.training.output_dir)
        manager.save(saved, expected_metadata=saved['metadata'], validator=lambda payload: None)
        self.train(resume=self.config.training.output_dir + '/latest.json')
        latest = self.latest()
        for name, tensor in saved['model'].items():
            self.assertTrue(torch.equal(tensor, latest['model'][name]), name)
        logs = sorted(Path(self.config.training.output_dir).glob('training_*.jsonl'))
        starts = [json.loads(line) for path in logs for line in path.read_text(encoding='utf-8').splitlines()
                  if json.loads(line)['event'] == '训练已启动' and json.loads(line)['resume_execution'] is not None]
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]['resume_execution']['resource_policy'], 'hardware_recalibrated')
        self.assertEqual(starts[0]['resume_execution']['previous']['cuda_name'], 'previous device profile')

    def test_finetune_freezing_real_update_and_strict_resume(self):
        self.train()
        parent = self.latest()
        target = deepcopy(self.config)
        target.training.output_dir = (self.fixture.root / 'finetune').as_posix()
        target.training.finetune_enabled = True
        target.training.finetune_ckpt_path = self.config.training.output_dir + '/latest.json'
        target.training.freezing_enabled = True
        target.training.frozen_params = ['phone']
        steps = []
        consume = TrainingRunner._consume

        def inspect_transfer(runner, batch):
            if not steps:
                self.assertEqual(runner.progress['step'], 0)
                self.assertTrue(torch.equal(runner.model.phone.weight.cpu(), parent['model']['phone.weight']))
                self.assertFalse(runner.model.phone.weight.requires_grad)
                steps.append(0)
            return consume(runner, batch)

        with patch.object(TrainingRunner, '_consume', inspect_transfer):
            self.train(target)
        final = self.latest(target)
        self.assertTrue(torch.equal(final['model']['phone.weight'], parent['model']['phone.weight']))
        self.assertNotIn('phone.weight', final['optimizer_parameter_names'])
        # 完整续训只恢复当前微调实验，不再重新应用父权重或重置声乐门控。
        self.train(target, resume=target.training.output_dir + '/latest.json')
        self.assertEqual(self.latest(target)['step'], 2)

    def test_recent_and_permanent_checkpoint_retention(self):
        config = deepcopy(self.config)
        config.training.max_steps = 5
        config.training.keep_checkpoints = 1
        config.training.permanent_ckpt_start = 2
        config.training.permanent_ckpt_interval = 2
        self.train(config)
        root = Path(config.training.output_dir)
        retained = sorted(read_checkpoint(path.relative_to(PROJECT_ROOT))['step']
                          for path in root.resolve().glob('step_*.pt'))
        self.assertEqual(retained, [2, 4, 5])

    # 此项实际生成声码器试听，不能以缺失资产的源码快照冒充真实音频验证。
    @unittest.skipUnless(all(Path(name).is_file() for name in (
        'checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt',
        'checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/config.json',
    )), '需要自行准备匹配的外部声码器权重与配置，才能验证真实 TensorBoard 试听')
    def test_tensorboard_media_and_scalars_use_one_run_and_do_not_change_training(self):
        self.train()
        reference = self.latest()
        config = deepcopy(self.config)
        config.training.output_dir = (self.fixture.root / 'with_tb').as_posix()
        config.training.tensorboard = True
        config.training.tensorboard_media_interval = 2
        config.training.num_valid_plots = 1
        config.training.val_with_vocoder = True
        self.train(config)
        observed = self.latest(config)
        for name, tensor in reference['model'].items():
            self.assertTrue(torch.equal(tensor, observed['model'][name]), name)
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        logdir = Path(config.training.output_dir) / 'tensorboard'
        events = EventAccumulator(str(logdir), size_guidance={'audio': 0, 'images': 0}).Reload()
        tags = events.Tags()
        self.assertIn('train/lr', tags['scalars'])
        self.assertIn('valid/loss/total', tags['scalars'])
        self.assertEqual(len(tags['images']), 1)
        self.assertEqual(len(tags['audio']), 2)
        self.assertEqual([item.step for item in events.Images(tags['images'][0])], [2])
        for tag in tags['audio']:
            entry = events.Audio(tag)[0]
            self.assertEqual(entry.step, 2)
            self.assertEqual(entry.sample_rate, config.audio['sample_rate'])


if __name__ == '__main__':
    unittest.main()
