"""H 动态采样与配置门禁：真实冻结缓存、帧预算、多 rank 和严格恢复。"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
import random
import json
import tempfile
import unittest

import numpy as np

from basics.config import Config, config_from_dict, load_config
from basics.contract import STATE_DIM, STATE_INDEX
from training.v3_data import FrameBatchSampler, V3Dataset, dynamic_range_sample_weight
from test.test_v3_training_integration import make_cache, small_config, fixture_trainer
from preprocessing.v3_cache import FrozenFeatureReader


def dynamic_fixture(seconds, range_db, *, active=True):
    """只提供采样函数读取的冻结字段，避免生成和处理无关的长音频。"""
    count = round(seconds * 44100 / 512)
    targets = np.zeros((count, STATE_DIM), np.float32)
    quality = np.ones_like(targets)
    db = np.linspace(-40., -40. + range_db / .8, count)
    targets[:, STATE_INDEX['dyn_log_rms']] = (db * np.log(10.) / 20. + 6.) / 8.
    return {'physical_targets': targets, 'physical_weights': quality,
        'frame_mask': np.ones(count, bool), 'voiced': np.full(count, active, bool),
        'audio_frame_mask': np.ones(count, bool)}


class HSamplingTests(unittest.TestCase):
    def test_formal_defaults_and_invalid_ranges(self):
        for task in ('variance', 'acoustic'):
            config = load_config('configs/' + task + '.yaml')
            self.assertEqual((config.loss.lf_cycle_coherence, config.loss.glottal_tilt,
                config.loss.state_coupling_diff), (.05, .03, .05))
            self.assertEqual((config.loss.glide_edge_seconds, config.loss.glide_edge_weight), (.15, 1.5))
            self.assertFalse(config.training.dynamic_range_oversample)
            for section, key, value in (('training', 'dynamic_range_oversample_max', 2.01),
                    ('training', 'dynamic_range_oversample', 1), ('loss', 'glide_edge_seconds', .151),
                    ('loss', 'glide_edge_weight', .9), ('loss', 'lf_cycle_coherence', -.01)):
                bad = deepcopy(config.to_dict())
                bad[section][key] = value
                with self.assertRaises(ValueError, msg=key):
                    config_from_dict(bad)

    def test_dynamic_long_phrase_receives_bounded_boost(self):
        self.assertEqual(dynamic_range_sample_weight(dynamic_fixture(6., 25.)), 1.)
        self.assertEqual(dynamic_range_sample_weight(dynamic_fixture(30., 5.)), 1.)
        weight = dynamic_range_sample_weight(dynamic_fixture(30., 25.))
        self.assertEqual(weight, 2.)
        self.assertLessEqual(dynamic_range_sample_weight(dynamic_fixture(36., 30.), maximum=1.4), 1.4)
        self.assertGreater(dynamic_range_sample_weight(dynamic_fixture(13., 18.)), 1.)

    def test_unknown_quiet_and_padding_do_not_manufacture_dynamics(self):
        arrays = dynamic_fixture(30., 0.)
        index = STATE_INDEX['dyn_log_rms']
        arrays['physical_targets'][:300, index] = np.nan
        arrays['physical_weights'][:300, index] = 0.
        self.assertEqual(dynamic_range_sample_weight(arrays), 1.)
        self.assertEqual(dynamic_range_sample_weight(dynamic_fixture(30., 25., active=False)), 1.)
        unknown = dynamic_fixture(30., 25.)
        unknown['voiced_mask'] = np.zeros_like(unknown['voiced'])
        self.assertEqual(dynamic_range_sample_weight(unknown), 1.)
        arrays['physical_weights'][0, index] = 1.
        with self.assertRaisesRegex(ValueError, 'NaN/Inf'):
            dynamic_range_sample_weight(arrays)

    def test_disabled_plan_keeps_original_shuffle(self):
        lengths = [8] * 12
        expected = list(range(len(lengths)))
        random.Random(712).shuffle(expected)
        sampler = FrameBatchSampler(lengths, 24, 3, 712)
        self.assertEqual([index for batch in sampler for index in batch], expected)

    def test_actual_epoch_multiplicity_never_exceeds_two(self):
        sampler = FrameBatchSampler([8] * 16, 24, 3, 712, weights=[1., 2.] * 8)
        values = [index for batch in sampler for index in batch]
        counts = Counter(values)
        self.assertEqual(counts, {index: 1 + index % 2 for index in range(16)})
        self.assertTrue(all(len(batch) * 8 <= 24 for batch in sampler))

    def test_weighted_multirank_plan_matches_one_global_plan(self):
        args = ([8] * 12, 16, 2, 31)
        weights = [2.] * 12
        global_sampler = FrameBatchSampler(*args, weights=weights)
        ranks = [FrameBatchSampler(*args, weights=weights, rank=rank, world_size=2) for rank in range(2)]
        self.assertEqual(len(ranks[0]), len(ranks[1]))
        interleaved = [batch for pair in zip(ranks[0], ranks[1]) for batch in pair]
        self.assertEqual(interleaved, list(global_sampler))

    def test_resume_replays_weighted_plan_across_epochs_and_rejects_changed_weights(self):
        args = ([8] * 13, 24, 3, 712)
        weights = [1.25, 1.75, 2.] * 4 + [1.]
        sampler = FrameBatchSampler(*args, weights=weights, epoch_indices=True)
        for unused in range(2):
            for batch in list(sampler):
                sampler.commit()
            sampler.next_epoch()
        sampler.commit()
        saved = deepcopy(sampler.state_dict())
        restored = FrameBatchSampler(*args, weights=weights, epoch_indices=True)
        restored.load_state_dict(saved)
        self.assertEqual(list(restored), list(sampler))
        changed = FrameBatchSampler(*args, weights=[1.] * 13, epoch_indices=True)
        before = deepcopy(changed.state_dict())
        with self.assertRaisesRegex(ValueError, 'weights_hash'):
            changed.load_state_dict(saved)
        self.assertEqual(changed.state_dict(), before)

    def test_invalid_weights_are_rejected(self):
        for weights in ([1.], [1., float('nan')], [1., 2.1], [False, 1.], [0., 1.]):
            with self.assertRaises(ValueError):
                FrameBatchSampler([8, 8], 16, 2, 31, weights=weights)

    def test_legacy_frozen_cache_reads_with_sampling_enabled_and_validation_stays_unweighted(self):
        root = Path('artifacts/h_section_20261210/sampling_tests')
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            temporary = Path(temporary).relative_to(Path.cwd())
            manifest = make_cache(temporary / 'cache')
            config = small_config(temporary / 'run')
            config.training.context_prob_zero = 1.
            config.training.dynamic_range_oversample = True
            binding = json.loads(Path(manifest).read_text(encoding='utf-8'))['binding']
            reader = FrozenFeatureReader(manifest, fixture_binding=binding)
            try:
                train = V3Dataset(manifest, config=config, reader=reader)
                valid = V3Dataset(manifest, config=config, reader=reader, split='valid')
                self.assertEqual(train.sampling_weights, (1.,) * len(train))
                self.assertIsNone(valid.sampling_weights)
                self.assertEqual(train[0]['state'].shape[-1], STATE_DIM)
                # 保留缓存独立的清浊有效性，供 H 验证分层使用；不可从 voiced 猜测未知帧。
                np.testing.assert_array_equal(valid[0]['voiced_mask'].numpy(),
                    reader[valid.entries[0]['uid']]['voiced_mask'])
            finally:
                reader.close()
            trainer = fixture_trainer(config, manifest, engineering=True)
            try:
                self.assertEqual(trainer.sampler.weights, trainer.train.sampling_weights)
            finally:
                trainer.close()


if __name__ == '__main__':
    unittest.main()
