"""共享中立先验采样的CPU检查：可重放、互斥路由及主随机流隔离。

只创建内存张量；不读取声库、不写入权重、不调用CUDA或训练入口。
运行：env/Scripts/python.exe -B -m unittest test.test_speaker_base_training -v
"""
from __future__ import annotations

import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from training.speaker_base import (BASE_RECORDS_KEY, INTERPOLATION_RECORDS_KEY,
                                   prepare_speaker_strength)


def sample(batch, **kwargs):
    """固定默认计数便于每项测试只改变需要比较的一个条件。"""
    arguments = dict(base_probability=.1, interpolation_probability=.2,
                     seed=20261202, rank=0, seen_microbatches=17)
    arguments.update(kwargs)
    return prepare_speaker_strength(batch, **arguments)


class SpeakerStrengthSamplingTests(unittest.TestCase):
    def test_zero_probabilities_return_same_object_before_any_sampling_or_copy(self):
        # 零概率应连无内容对象都不读取；无效计数在禁用路径无关紧要。
        original = object()
        rng = torch.random.get_rng_state().clone()
        with patch('training.speaker_base.torch.Generator', side_effect=AssertionError('不应构造Generator')):
            actual = sample(original, base_probability=0., interpolation_probability=0.,
                            seed=None, rank=True, seen_microbatches=-1)
        self.assertIs(actual, original)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_shallow_copy_and_cpu_integer_counts_match_actual_routes(self):
        batch = {'speaker_id': torch.arange(4096) % 3, 'targets': torch.ones(2),
                 'metadata': {'same_reference': True}}
        actual = sample(batch)
        self.assertIsNot(actual, batch)
        self.assertNotIn('speaker_strength', batch)
        for name, value in batch.items():
            self.assertIs(actual[name], value, name)
        strength = actual['speaker_strength']
        self.assertEqual(strength.shape, batch['speaker_id'].shape)
        self.assertEqual(strength.device, batch['speaker_id'].device)
        self.assertEqual(strength.dtype, torch.float32)
        base = strength == 0.
        interpolation = (strength > 0.) & (strength < 1.)
        self.assertEqual(type(actual[BASE_RECORDS_KEY]), int)
        self.assertEqual(type(actual[INTERPOLATION_RECORDS_KEY]), int)
        self.assertEqual(actual[BASE_RECORDS_KEY], int(base.sum()))
        self.assertEqual(actual[INTERPOLATION_RECORDS_KEY], int(interpolation.sum()))
        self.assertTrue(bool((base | interpolation | (strength == 1.)).all()))
        # 该固定种子的大批次要实际覆盖三个路由；不是只检查范围就宣称采样有效。
        self.assertTrue(300 < int(base.sum()) < 520)
        self.assertTrue(650 < int(interpolation.sum()) < 1000)

    def test_certain_base_and_certain_interpolation_exclude_wrong_endpoints(self):
        batch = {'speaker_id': torch.zeros(8192, dtype=torch.long)}
        base = sample(batch, base_probability=1., interpolation_probability=0.)
        self.assertTrue(bool((base['speaker_strength'] == 0.).all()))
        self.assertEqual((base[BASE_RECORDS_KEY], base[INTERPOLATION_RECORDS_KEY]), (8192, 0))
        interpolation = sample(batch, base_probability=0., interpolation_probability=1.)
        strength = interpolation['speaker_strength']
        self.assertTrue(bool(((strength > 0.) & (strength < 1.)).all()))
        self.assertGreater(int(strength.unique().numel()), 8000)
        self.assertEqual((interpolation[BASE_RECORDS_KEY], interpolation[INTERPOLATION_RECORDS_KEY]), (0, 8192))

    def test_probabilities_summing_to_one_never_leave_full_speaker_records(self):
        actual = sample({'speaker_id': torch.arange(1024)}, base_probability=.3, interpolation_probability=.7)
        self.assertEqual(actual[BASE_RECORDS_KEY] + actual[INTERPOLATION_RECORDS_KEY], 1024)
        self.assertFalse(bool(actual['speaker_strength'].eq(1.).any()))

    def test_identical_counters_replay_after_unrelated_main_rng_draws(self):
        batch = {'speaker_id': torch.zeros(512, dtype=torch.long)}
        expected = sample(batch)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(934)
            torch.rand(199)
            actual = sample(batch)
        self.assertTrue(torch.equal(expected['speaker_strength'], actual['speaker_strength']))
        self.assertEqual(expected[BASE_RECORDS_KEY], actual[BASE_RECORDS_KEY])
        self.assertEqual(expected[INTERPOLATION_RECORDS_KEY], actual[INTERPOLATION_RECORDS_KEY])

    def test_seed_rank_and_seen_microbatches_each_change_the_local_stream(self):
        batch = {'speaker_id': torch.zeros(1024, dtype=torch.long)}
        expected = sample(batch)['speaker_strength']
        for changes in ({'seed': 20261203}, {'rank': 1}, {'seen_microbatches': 18}):
            with self.subTest(changes=changes):
                self.assertFalse(torch.equal(expected, sample(batch, **changes)['speaker_strength']))

    def test_sampling_preserves_torch_python_and_numpy_main_rng(self):
        batch = {'speaker_id': torch.zeros(128, dtype=torch.long)}
        torch_rng = torch.random.get_rng_state().clone()
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        sample(batch)
        self.assertTrue(torch.equal(torch_rng, torch.random.get_rng_state()))
        self.assertEqual(python_rng, random.getstate())
        after = np.random.get_state()
        self.assertEqual(numpy_rng[0], after[0])
        np.testing.assert_array_equal(numpy_rng[1], after[1])
        self.assertEqual(numpy_rng[2:], after[2:])

    def test_invalid_probabilities_and_overflow_sized_integers_are_rejected(self):
        invalid = (True, False, None, '0.1', float('nan'), float('inf'), -float('inf'),
                   -.01, 1.01, 10**1000)
        for name in ('base_probability', 'interpolation_probability'):
            for value in invalid:
                with self.subTest(name=name, value=type(value).__name__), self.assertRaises(ValueError):
                    sample({}, **{name: value})
        with self.assertRaises(ValueError):
            sample({}, base_probability=.6, interpolation_probability=.5)

    def test_active_sampling_requires_strict_nonnegative_replay_counters(self):
        batch = {'speaker_id': torch.zeros(1, dtype=torch.long)}
        for name in ('seed', 'rank', 'seen_microbatches'):
            for value in (True, False, -1, 1., '1', None):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    sample(batch, **{name: value})
        with self.assertRaises(ValueError):
            sample(batch, seed=2**63)
        sample(batch, seed=2**63 - 1, rank=10**20, seen_microbatches=10**30)

    def test_invalid_speaker_id_contract_is_rejected(self):
        invalid = (None, [0, 1], torch.tensor([0., 1.]), torch.tensor([True]),
                   torch.tensor(0), torch.ones(2, 1, dtype=torch.long), torch.tensor([], dtype=torch.long))
        for speaker_id in invalid:
            with self.subTest(speaker_id=type(speaker_id).__name__), self.assertRaises(ValueError):
                sample({'speaker_id': speaker_id})
        with self.assertRaises(ValueError):
            sample(None)

    def test_zero_selected_records_still_emit_both_explicit_zero_counts(self):
        actual = sample({'speaker_id': torch.zeros(4, dtype=torch.long)},
                        base_probability=1e-300, interpolation_probability=1e-300)
        self.assertEqual((actual[BASE_RECORDS_KEY], actual[INTERPOLATION_RECORDS_KEY]), (0, 0))
        self.assertTrue(bool(actual['speaker_strength'].eq(1.).all()))


if __name__ == '__main__':
    unittest.main()
