"""紧凑 VAR：使用两版各自的真实头宽测试 CUDA，并用小型数据检查完整更新事务。"""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from basics.config import PROJECT_ROOT, load_config
from modules.neural.split import VarianceSinger
from test.test_v3_model import fixture_batch, fixture_config
from training.var_packed import packed_forward


def _batch(device):
    batch = fixture_batch(device=device)
    batch['frame_mask'][1, 19:] = False
    batch['duration_score'] = torch.tensor(
        [[[1., 0., .2, 65., 0.], [0., 1., .2, 65., 0.], [1., 1., .3, 0., 1.]]] * 2, device=device)
    return batch


class PackedTests(unittest.TestCase):
    def test_padding_isolation_gradients_and_holes(self):
        torch.manual_seed(9)
        model = VarianceSinger(fixture_config(), 6, 2, 1).train()
        batch = _batch('cpu')
        ref = model(batch)
        out = packed_forward(model, batch, limit=0)
        for k in ('state', 'log_duration', 'voiced_logits', 'oral_polarity_logits'):
            torch.testing.assert_close(out[k], ref[k], atol=3e-5, rtol=2e-4)
        params = (model.duration[0].weight, model.planner.layers[0].depthwise.weight,
                  model.refiner.layers[0].attention.qkv.weight)
        def gradients(pred):
            return torch.autograd.grad(pred['state'].square().mean() + pred['log_duration'].square().mean(), params)
        expected, actual = gradients(ref), gradients(out)
        self.assertTrue((actual[0][:, -5:].abs().sum(0) > 0).all())
        for a, b in zip(expected, actual):
            torch.testing.assert_close(a, b, atol=3e-5, rtol=2e-4)
        # 第二句的音符和身份都替换，第一句的每个状态必须逐位一致。
        batch['note_midi'][1] = 51.
        batch['speaker_id'][1] = 0
        torch.testing.assert_close(packed_forward(model, batch)['state'][0], out['state'][0], rtol=0, atol=0)
        batch['frame_mask'][0, 8] = False
        torch.testing.assert_close(model(batch)['state'], packed_forward(model, batch)['state'], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                         and torch.backends.cuda.is_flash_attention_available(), '缺少支持 BF16 变长注意力的 GPU')
    def test_cuda_real_width_and_dropout_backward(self):
        torch.manual_seed(98)
        cfg = load_config('configs/variance.yaml')
        # 只缩短这个测试的层数，保留真实头数、卷积核、FFN 和 BF16 混合精度。
        m = cfg.model
        m.encoder_layers = m.state_layers = m.phonator_layers = m.flow_layers = 1
        model = VarianceSinger(cfg, 6, 2, 1).cuda().eval()
        batch = _batch('cuda')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            ref, out = model(batch), packed_forward(model, batch)
        torch.testing.assert_close(ref['log_duration'], out['log_duration'], rtol=0, atol=0)
        self.assertLess((ref['state'] - out['state']).abs().mean().item(), .01)
        model.train()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = packed_forward(model, batch, limit=0)
            loss = out['state'].square().mean() + out['log_duration'].square().mean()
        loss.backward()
        for p in (model.duration[0].weight, model.planner.layers[0].attention.qkv.weight,
                  model.refiner.layers[0].ff1.expand.weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        from test.test_v3_training_integration import make_cache
        from unittest.mock import patch
        # 只在项目 work 下构造显式 test_only 夹具，退出时自动清理。
        folder = Path('work')
        folder.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(prefix='test_var_speed_', dir=folder)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve().relative_to(PROJECT_ROOT)
        self.manifest = make_cache(self.root / 'data')
        self.references = self.root / 'references.json'
        where = patch('training.var_validation.reference_path', return_value=self.references)
        where.start()
        self.addCleanup(where.stop)

    def reader(self):
        from preprocessing.v3_cache import FrozenFeatureReader
        binding = json.loads(Path(self.manifest).read_bytes())['binding']
        reader = FrozenFeatureReader(self.manifest, fixture_binding=binding)
        self.addCleanup(reader.close)
        return reader

    def test_flat_index_and_stage(self):
        from basics.cache_layout import cache_manifest_path
        from training.transfer import configure_stage, stage_window
        from preprocessing.v3_cache import FrozenFeatureReader
        for task in ('variance', 'acoustic'):
            cfg = load_config('configs/' + task + '.yaml')
            for stage, start, end in (('pretrain', 0, 50000), ('finetune', 50000, 80000)):
                t = configure_stage(cfg, stage).training
                window = stage_window(t)
                self.assertEqual((window.stage_start, window.stage_end), (start, end))
                self.assertEqual(t.output_dir, f'work/checkpoints/{task}/{stage}')
                self.assertEqual(t.prepared_dir, 'data/binary')
        folder = self.root / 'data'
        pre = folder / 'index_pretrain.json'
        doc = json.loads(Path(self.manifest).read_bytes())
        pre.write_bytes(Path(self.manifest).read_bytes())
        self.assertEqual(cache_manifest_path(folder, 'pretrain'), pre)
        with FrozenFeatureReader(pre, fixture_binding=doc['binding']) as reader:
            self.assertEqual(len(reader), 4)
        other = folder / 'index_finetune.json'
        self.assertEqual(cache_manifest_path(folder, 'finetune'), other)
        other.write_bytes(pre.read_bytes())
        with self.assertRaisesRegex(ValueError, '阶段不匹配'):
            FrozenFeatureReader(other, fixture_binding=doc['binding'])

    def test_cumulative_handoff_and_finetune_resume(self):
        """在测试中用 2→4 的短分界实际更新，检查交接、内部时钟和恢复点。"""
        from unittest.mock import patch
        from test.test_v3_training_integration import small_config, fixture_trainer, make_cache, tree_equal
        from training.transfer import configure_stage
        from utils.checkpoint import read_checkpoint
        with patch('training.transfer.PRETRAIN_END_STEP', 2):
            parent = small_config(self.root / 'pre')
            parent.training.max_steps = 4
            pre = fixture_trainer(parent, self.manifest, engineering=True)
            self.assertEqual(pre.run()['step'], 2)
            path = (self.root / 'pre' / 'latest.json').as_posix()
            manifest = make_cache(self.root / 'fine_data', stage='finetune')
            config = small_config(self.root / 'fine')
            config.training.max_steps = 4
            configure_stage(config, 'finetune', init_checkpoint=path)
            fine = fixture_trainer(config, manifest, engineering=True)
            self.addCleanup(fine.close)
            self.assertEqual((fine.step, fine.global_step, fine.ema_updates), (0, 2, 2))
            saved = read_checkpoint(path)
            tree_equal(self, dict(fine.model.state_dict()), saved['model'])
            tree_equal(self, fine.ema, saved['ema'])
            tree_equal(self, fine.optimizer.state_dict(), saved['optimizer'])
            self.assertEqual(fine.microbatch, saved['microbatch'])
            self.assertEqual(fine.sampler.consumed_batches, 0)
            self.assertEqual(fine.run(steps=1)['step'], 3)
            resumed = fixture_trainer(config, manifest, engineering=True)
            self.addCleanup(resumed.close)
            self.assertEqual((resumed.step, resumed.global_step, resumed.ema_updates), (1, 3, 3))
            self.assertEqual(resumed.run()['step'], 4)
            final = read_checkpoint((self.root / 'fine' / 'latest.json').as_posix())
            self.assertEqual((final['step'], final['schedule']['completed_steps']), (4, 4))
            self.assertEqual(final['rank_states'][0]['sampler']['consumed_batches'], 4)
            self.assertEqual(final['microbatch'], 8)

    def test_acoustic_dataset_switch_keeps_teacher_and_next_update(self):
        """以短分界跑两套真实小网络和 PC-NSF，精调中断恢复须与直接跑完逐值一致。"""
        from unittest.mock import patch
        from test.test_v3_training_integration import small_config, fixture_trainer, make_cache, tree_equal
        from training.transfer import configure_stage
        from utils.checkpoint import CheckpointError, read_checkpoint
        fine_data = make_cache(self.root / 'labeled', stage='finetune', train_count=2)

        def build(task, name, parent=None):
            config = small_config(self.root / name, task)
            t = config.training
            t.max_steps = 4
            t.accumulate_grad_batches = 1
            t.ema_update_every = 3  # 第一次 EMA 恰在换库之后，不能漏掉。
            t.teacher_hold_steps, t.teacher_decay_steps, t.teacher_min_ratio = 0, 1, 0.
            if task == 'acoustic':
                t.variance_checkpoint = (self.root / 'var_final/latest.json').as_posix()
            configure_stage(config, 'finetune' if parent else 'pretrain', init_checkpoint=parent)
            return config

        def start(config):
            data = self.manifest if config.training.dataset_stage == 'pretrain' else fine_data
            obj = fixture_trainer(config, data, engineering=True)
            self.addCleanup(obj.close)
            return obj

        with patch('training.transfer.PRETRAIN_END_STEP', 2):
            start(build('variance', 'var_pre')).run()
            start(build('variance', 'var_final', (self.root / 'var_pre/latest.json').as_posix())).run()
            pre = start(build('acoustic', 'aco_pre'))
            pre.run()
            parent = (self.root / 'aco_pre/latest.json').as_posix()
            saved = read_checkpoint(parent)
            bad = build('acoustic', 'different', parent)
            bad.loss.flow *= .5
            with self.assertRaisesRegex(CheckpointError, '训练配置不同'):
                start(bad)
            first = start(build('acoustic', 'resume', parent))
            self.assertEqual(first.teacher_identity, saved['teacher_identity'])
            self.assertEqual(first.teacher_identity['dataset_stage'], 'finetune')
            self.assertEqual((first.global_step, first.microbatch, first.sampler.consumed_batches), (2, 2, 0))
            tree_equal(self, dict(first.model.state_dict()), saved['model'])
            tree_equal(self, first.ema, saved['ema'])
            tree_equal(self, first.optimizer.state_dict(), saved['optimizer'])
            first.run(steps=1)
            resumed = start(build('acoustic', 'resume', parent))
            self.assertEqual((resumed.global_step, resumed.ema_updates, resumed.sampler.consumed_batches), (3, 1, 1))
            resumed.run()
            start(build('acoustic', 'direct', parent)).run()
            actual = read_checkpoint((self.root / 'resume/latest.json').as_posix())
            expected = read_checkpoint((self.root / 'direct/latest.json').as_posix())
            for key in ('model', 'optimizer', 'ema', 'schedule', 'rank_states', 'teacher_identity'):
                tree_equal(self, actual[key], expected[key], key)

    def test_validation_matches_original_and_rejects_damaged_cache(self):
        from training.var_validation import ValidationPipeline, load_references
        from test.test_v3_training_integration import small_config, fixture_trainer
        cfg = small_config(self.root / 'original')
        trainer = fixture_trainer(cfg, self.manifest, engineering=True)
        self.addCleanup(trainer.close)
        baseline = trainer.validate()
        cfg.training.num_workers = 1
        pipeline = ValidationPipeline(trainer.valid, cfg)
        self.addCleanup(pipeline.close)
        for _ in range(2):
            result = pipeline.evaluate(trainer.model.eval(), trainer.device, 0)
            self.assertEqual(result['losses'], baseline['losses'])
            self.assertEqual(result['physical_metrics'], baseline['physical_metrics'])
            self.assertEqual(result['physical_samples'], baseline['physical_samples'])
        data = json.loads(self.references.read_bytes())
        data['hash'] = '0' * 64
        self.references.write_text(json.dumps(data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '摘要'):
            load_references(trainer.valid, cfg)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                         and torch.backends.cuda.is_flash_attention_available(), '需要 BF16 CUDA')
    def test_cuda_training_resume_and_tensorboard(self):
        from training.var_fast import FastVarianceTrainer
        from test.test_v3_training_integration import small_config, tree_equal
        from utils.checkpoint import read_checkpoint, CheckpointError
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        cfg = small_config(self.root / 'resumed')
        cfg.model.hidden_size, cfg.model.num_heads = 64, 1
        t = cfg.training
        t.device = t.validation_device = 'cuda'
        t.precision = 'bf16'
        t.tensorboard = True
        t.validate_every = t.tensorboard_media_interval = t.num_valid_plots = 1
        t.num_workers, t.max_batch_size, t.accumulate_grad_batches = 1, 2, 1

        def train(config, steps, previous=None):
            trainer = FastVarianceTrainer(config, self.manifest, engineering=True,
                                          feature_reader=self.reader())
            self.addCleanup(trainer.close)
            if previous is not None:
                # 加载瞬间模型、EMA、优化器槽、随机流和采样器必须逐位恢复。
                from training.runner import _capture_rng
                from utils.checkpoint import cpu_tree
                for key, values in (('model', trainer.model.state_dict()), ('ema', trainer.ema),
                                    ('optimizer', trainer.optimizer.state_dict())):
                    tree_equal(self, cpu_tree(dict(values)), previous[key], key)
                tree_equal(self, trainer.sampler.state_dict(), previous['rank_states'][0]['sampler'])
                tree_equal(self, _capture_rng(trainer.device), previous['rank_states'][0]['rng'])
            trainer.run(steps=steps)
            return read_checkpoint(config.training.output_dir + '/latest.json')

        baseline = deepcopy(cfg)
        baseline.training.output_dir = (self.root / 'baseline').as_posix()
        expected = train(baseline, 2)
        previous = train(cfg, 1)
        with self.assertRaisesRegex(CheckpointError, 'source_identity'):
            FastVarianceTrainer(cfg, self.manifest, engineering=True, from_dense=True,
                                feature_reader=self.reader())
        actual = train(cfg, 1, previous)
        for key in ('rank_states', 'step', 'schedule', 'ema_updates'):
            tree_equal(self, actual[key], expected[key], key)
        # 上面的加载及所有时钟仍逐位验证。CUDA 的线性插值、Flash 反向和
        # gather 梯度归约不保证加法次序；新算出的 FP32 值另作严格数值对照。
        for key in ('model', 'ema'):
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-6, atol=1e-8)
        for got, want in zip(actual['optimizer']['optimizers'], expected['optimizer']['optimizers'], strict=True):
            tree_equal(self, got['param_groups'], want['param_groups'])
            torch.testing.assert_close(got['state'], want['state'], rtol=1e-6, atol=1e-9)
            for idx, slots in got['state'].items():
                tree_equal(self, slots['step'], want['state'][idx]['step'])
        events = EventAccumulator(str(self.root / 'resumed' / 'tensorboard')).Reload()
        self.assertIn('preview/sample_00/duration', events.Tags()['images'])
        self.assertEqual([event.step for event in events.Images('preview/sample_00/pitch')], [1, 2])
        self.assertIn('valid/loss/total', events.Tags()['scalars'])
