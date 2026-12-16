"""单卡 BF16：普通断点切换、真实声码器反向和严格二次恢复。"""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from basics.config import PROJECT_ROOT
from preprocessing.v3_cache import FrozenFeatureReader
from test.test_v3_training_integration import make_cache, small_config, fixture_trainer, tree_equal
from training.aco_fast import FastAcousticTrainer, execution_identity
from training.runner import _capture_rng, _training_identity
from utils.checkpoint import CheckpointError, cpu_tree, read_checkpoint


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                     and torch.backends.cuda.is_flash_attention_available(), '需要 BF16 变长注意力')
class ResumeTests(unittest.TestCase):
    def test_strict_transition_clock_rng_and_live_vocoder(self):
        Path('work').mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(prefix='test_aco_resume_', dir='work')
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve().relative_to(PROJECT_ROOT)
        manifest = make_cache(root / 'data', train_count=4)
        binding = json.loads(Path(manifest).read_bytes())['binding']
        teacher = small_config(root / 'teacher')
        teacher.model.hidden_size, teacher.model.num_heads = 64, 1
        fixture_trainer(teacher, manifest, engineering=True).run(steps=1)
        cfg = small_config(root / 'aco', 'acoustic')
        cfg.model.hidden_size, cfg.model.num_heads = 64, 1
        t = cfg.training
        t.variance_checkpoint = (root / 'teacher/latest.json').as_posix()
        t.device = t.teacher_device = t.validation_device = 'cuda'
        t.precision, t.max_batch_size, t.accumulate_grad_batches = 'bf16', 2, 1
        t.validate_every = 2
        t.teacher_hold_steps, t.teacher_decay_steps, t.teacher_min_ratio = 0, 1, 0.
        latest = (root / 'aco/latest.json').as_posix()
        fixture_trainer(cfg, manifest, engineering=True).run(steps=1)
        original = read_checkpoint(latest)
        self.assertEqual(original['source_identity'], _training_identity())

        def resume(convert):
            reader = FrozenFeatureReader(manifest, fixture_binding=binding)
            self.addCleanup(reader.close)
            owner = FastAcousticTrainer(cfg, manifest, engineering=True, feature_reader=reader,
                                        from_dense=convert, resume=latest)
            self.addCleanup(owner.close)
            return owner

        def verify(owner, saved):
            self.assertEqual(owner.teacher_identity, saved['teacher_identity'])
            for name, value in (('model', owner.model.state_dict()), ('ema', owner.ema),
                                ('optimizer', owner.optimizer.state_dict())):
                tree_equal(self, cpu_tree(dict(value)), saved[name], name)
            tree_equal(self, owner.sampler.state_dict(), saved['rank_states'][0]['sampler'])
            tree_equal(self, _capture_rng(owner.device), saved['rank_states'][0]['rng'])
            self.assertEqual((owner.step, owner.microbatch, owner.ema_updates),
                             (saved['step'], saved['microbatch'], saved['ema_updates']))

        with self.assertRaisesRegex(CheckpointError, 'source_identity'):
            resume(False)
        migrated = resume(True)
        verify(migrated, original)
        migrated.run(steps=1)
        packed = read_checkpoint(latest)
        self.assertEqual(packed['source_identity'], execution_identity())
        self.assertEqual(packed['step'], 2)
        for prefix in ('mel.', 'flow.output.', 'source_filter.'):
            self.assertTrue(any(k.startswith(prefix) and not torch.equal(v, original['model'][k])
                                for k, v in packed['model'].items()), prefix)
        val = json.loads((root / 'aco/validation_latest.json').read_bytes())
        self.assertEqual((val['step'], val['samples'], val['weights']), (2, 1, 'ema'))
        self.assertIn('wave_stft', val['losses'])
        with self.assertRaisesRegex(CheckpointError, 'source_identity'):
            resume(True)
        again = resume(False)
        verify(again, packed)
        again.run(steps=1)
        committed = read_checkpoint(latest)
        self.assertEqual((committed['step'], committed['microbatch'], committed['ema_updates']), (3, 3, 3))


if __name__ == '__main__':
    unittest.main()
