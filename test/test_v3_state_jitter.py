"""G.5 的 CPU 状态抖动门禁：物理主轴、干净目标、成对增益、RNG 和导出。

使用真实小结构 ACO 前向；不加载外部模型，不创建缓存，不启动 CUDA。
"""
from __future__ import annotations

from copy import deepcopy
import unittest
from unittest.mock import patch

import torch

from basics.contract import STATE_INDEX
from modules.neural.split import AcousticSinger
from modules.neural.oral_gain import controlled_gain_intervention
from test.test_v3_context import dataset, short_config
from training.v3_data import collate_v3


class StateJitterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(905)
        self.config = short_config('acoustic')
        self.config.training.aco_state_jitter_std_min = .01
        self.config.training.aco_state_jitter_std_max = .02
        self.config.training.oral_gain_probability = 0.
        self.batch = collate_v3([dataset(self.config)[(2, 1)]])
        self.model = AcousticSinger(self.config, 5, 2, 1).train()

    def test_training_jitters_only_five_to_thirty_two_and_never_mutates_truth(self):
        before = {name: value.clone() for name, value in self.batch.items() if isinstance(value, torch.Tensor)}
        out = self.model(self.batch)
        state = self.batch['state']
        self.assertTrue(torch.equal(out['code'][..., :5], state[..., :5]))
        self.assertGreater((out['code'][..., 5:] - state[..., 5:]).abs().sum().item(), 0.)
        self.assertLessEqual(out['code'].abs().max().item(), 1.)
        self.assertTrue(torch.equal(out['f0'], self.batch['f0']))
        self.assertTrue(torch.equal(out['voiced'], self.batch['voiced']))
        for name in ('waveform', 'mel', 'macro_env', 'state_target', 'state', 'f0', 'voiced', 'state_weight'):
            self.assertTrue(torch.equal(self.batch[name], before[name]), name)
        out['mel'].square().mean().backward()
        self.assertTrue(torch.isfinite(self.model.mel.weight.grad).all())
        self.assertGreater(self.model.mel.weight.grad.abs().sum().item(), 0.)

    def test_per_sample_std_distribution_padding_and_no_pitch_noise(self):
        self.config.training.aco_state_jitter_std_min = self.config.training.aco_state_jitter_std_max = .015
        state = torch.zeros(3, 1200, 32)
        mask = torch.ones(3, 1200, dtype=torch.bool)
        mask[:, -17:] = False
        delta = self.model._sample_state_jitter(state, mask)
        self.assertEqual(delta[..., :5].abs().sum().item(), 0.)
        self.assertEqual(delta[~mask].abs().sum().item(), 0.)
        for row in delta[..., 5:]:
            self.assertAlmostEqual(row[:-17].std().item(), .015, delta=.0005)
        # 填入边界物理条件时必须夹回合法域；padding 在 render 中归零。
        batch = deepcopy(self.batch)
        batch['frame_mask'][:, -3:] = False
        batch['state'][..., 5:] = .999
        out = self.model(batch)
        self.assertEqual(out['code'][:, -3:].abs().sum().item(), 0.)
        self.assertLessEqual(out['code'].abs().max().item(), 1.)

    def test_eval_no_grad_export_tracing_and_zero_std_do_not_consume_jitter_rng(self):
        state, mask = self.batch['state'], self.batch['frame_mask']
        for mode in ('eval', 'no_grad', 'export', 'tracing', 'disabled'):
            self.model.train(mode != 'eval')
            lower = self.config.training.aco_state_jitter_std_min
            upper = self.config.training.aco_state_jitter_std_max
            if mode == 'disabled':
                self.config.training.aco_state_jitter_std_min = self.config.training.aco_state_jitter_std_max = 0.
            rng = torch.get_rng_state().clone()
            with torch.set_grad_enabled(mode != 'no_grad'), \
                    patch('torch.onnx.is_in_onnx_export', return_value=mode == 'export'), \
                    patch('torch.jit.is_tracing', return_value=mode == 'tracing'):
                self.assertIsNone(self.model._sample_state_jitter(state, mask), mode)
                output = self.model.render_external(self.batch, self.batch['f0'], self.batch['voiced'], state)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()), mode)
            self.assertTrue(torch.equal(output['code'], state), mode)
            self.config.training.aco_state_jitter_std_min = lower
            self.config.training.aco_state_jitter_std_max = upper

    def test_rng_restore_reproduces_real_training_forward_exactly(self):
        rng = torch.get_rng_state().clone()
        first = self.model(self.batch)
        torch.set_rng_state(rng)
        second = self.model(self.batch)
        for name in ('code', 'mel', 'macro_env', 'source_filter'):
            self.assertTrue(torch.equal(first[name], second[name]), name)

    def test_pair_shares_identical_increment_and_target_only_gain_support(self):
        self.config.training.oral_gain_probability = 1.
        self.config.loss.oral_gain_decoupling = .05
        self.batch['state'][..., 5:] = 0.
        self.batch['state_target'] = self.batch['state'].clone()
        calls = []
        original = self.model.render_external
        def record(batch, f0, voiced, state, **kwargs):
            output = original(batch, f0, voiced, state, **kwargs)
            calls.append((state.detach().clone(), output['code'].detach().clone(), kwargs.get('state_jitter')))
            return output
        with patch.object(self.model, 'render_external', side_effect=record), \
                patch.object(self.model, '_sample_state_jitter', wraps=self.model._sample_state_jitter) as sample:
            output = self.model(self.batch)
        self.assertIn('oral_gain', output)
        self.assertEqual(sample.call_count, 1)
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0][2], calls[1][2])
        torch.testing.assert_close(calls[0][1] - calls[0][0], calls[1][1] - calls[1][0], atol=1.e-7, rtol=0.)
        cut = int(self.batch['context_frames'][0])
        self.assertEqual(output['oral_gain']['weight'][:, :cut].sum().item(), 0.)
        self.assertTrue(torch.equal(output['oral_gain']['state'][:, :cut], self.batch['state'][:, :cut]))

    def test_zero_gain_pair_replays_jitter_dropout_and_backward(self):
        self.config.training.oral_gain_probability = 1.
        self.config.loss.oral_gain_decoupling = .05
        self.config.model.dropout = self.config.model.drop_path_rate = .1
        self.model = AcousticSinger(self.config, 5, 2, 1).train()
        def zero_gain(state, batch, voiced, *, max_db):
            return {'state': state, 'log_gain': state.new_zeros(1, 1, 1),
                    'gain_db': state.new_zeros(1), 'weight': batch['loss_frame_mask'].float()}
        with patch('modules.neural.oral_gain.controlled_gain_intervention', side_effect=zero_gain):
            output = self.model(self.batch)
        self.assertTrue(torch.equal(output['mel'], output['oral_gain']['mel']))
        output['oral_gain']['mel'].mean().backward()
        self.assertTrue(torch.isfinite(self.model.mel.weight.grad).all())

    def test_group_selection_and_invalid_pitch_groups(self):
        self.config.training.aco_state_jitter_groups = ['oral_projection', 'egg']
        delta = self.model._sample_state_jitter(self.batch['state'], self.batch['frame_mask'])
        self.assertGreater(delta[..., 28:32].abs().sum().item(), 0.)
        self.assertGreater(delta[..., 9].abs().sum().item(), 0.)
        self.assertEqual(delta[..., :9].abs().sum().item(), 0.)
        self.assertEqual(delta[..., 10:28].abs().sum().item(), 0.)
        for invalid in (['f0'], ['voiced'], ['unknown'], 'oral_projection'):
            self.config.training.aco_state_jitter_groups = invalid
            with self.assertRaises(ValueError):
                self.model._sample_state_jitter(self.batch['state'], self.batch['frame_mask'])

    def test_invalid_std_rejected_and_parameter_state_dict_unchanged(self):
        count = sum(parameter.numel() for parameter in self.model.parameters())
        keys = tuple(self.model.state_dict())
        for low, high in ((-.01, .02), (.03, .02), (.01, float('nan')), (0., .2)):
            self.config.training.aco_state_jitter_std_min = low
            self.config.training.aco_state_jitter_std_max = high
            with self.assertRaises(ValueError):
                self.model._sample_state_jitter(self.batch['state'], self.batch['frame_mask'])
        self.assertEqual(count, sum(parameter.numel() for parameter in self.model.parameters()))
        self.assertEqual(keys, tuple(self.model.state_dict()))


if __name__ == '__main__':
    unittest.main()
