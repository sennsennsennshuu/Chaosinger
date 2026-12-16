"""用物理量而非实现细节核对力度、高频与真实帧边界的监督。"""
import math
import unittest

import torch

from basics.contract import STATE_INDEX
from test.test_v3_h_physical import objective_fixture
from training.physical_objective import supervised_objectives


class EnergyTrajectoryTests(unittest.TestCase):
    def test_real_scale_and_gradient_direction(self):
        # 三分贝偏差在整段出现时，所有帧的反传方向都应恢复音量，
        # 并有足够梯度对抗契约全范围回归产生的压缩。
        for field, branch, delta in (
            ('dyn_log_rms', 'dynamics', 3. * math.log(10.) / 160.),
            ('hf_aperiodic_db_3', 'hf_energy', 3. / 70.)):
            config, batch, output = objective_fixture(5)
            index = STATE_INDEX[field]
            batch['state_weight'][..., index] = .03
            batch['state_target'][..., index] = delta
            supervised_objectives(output, batch, config)[branch].backward()
            grad = output['state'].grad[..., index]
            self.assertTrue((grad < 0).all())
            self.assertGreater(float(grad.abs().sum()), 5. * delta)

    def test_unknown_and_context_do_not_make_false_transitions(self):
        config, batch, output = objective_fixture(7)
        batch['audio_frame_mask'] = torch.tensor([[True, True, True, False, True, True, True]])
        batch['loss_frame_mask'][0, 0] = False
        rms = STATE_INDEX['dyn_log_rms']
        batch['state_weight'][..., rms] = 1.
        batch['state_weight'][0, 6, rms] = 0.
        batch['state_target'][0, [0, 3, 6], rms] = float('nan')
        batch['state_target'][0, 1:3, rms] = .1
        batch['state_target'][0, 4:6, rms] = -.1
        values = supervised_objectives(output, batch, config)
        values['total'].backward()
        self.assertTrue(torch.isfinite(output['state'].grad).all())
        self.assertEqual(int(output['state'].grad[0, [0, 3, 6]].count_nonzero()), 0)
        # 洞两侧各自是平台，任一平台翻转都不应凭空产生跨洞斜率。
        batch['state_target'][0, 4:6, rms] = .1
        same = supervised_objectives(output, batch, config)
        torch.testing.assert_close(values['dynamics'], same['dynamics'])

    def test_pitch_in_cents_is_register_invariant_and_excludes_rests(self):
        config, batch, output = objective_fixture(4)
        f0 = STATE_INDEX['f0']
        for name in ('f0', 'base_cents', 'transition_cents'):
            batch['state_weight'][..., STATE_INDEX[name]] = 1.
        batch['note_rest'][0, 2] = True
        batch['note_mask'][0, 3] = False
        # 同样高半音的 220 和 880 Hz，新的相对项应在 log Hz 上给出相同梯度。
        from training.physical_objective import _sung_pitch_loss
        target = torch.tensor([[220., 880., 0., 0.]])
        batch['state_target'][..., f0] = target / 2000. - 1.
        hz = (target * 2. ** (1. / 12.)).requires_grad_()
        loss = _sung_pitch_loss(hz, batch['state_target'], batch['state_weight'], batch)
        loss.backward()
        self.assertGreater(float(hz.grad[0, 0]), 0.)
        torch.testing.assert_close(hz.grad[0, 0], 4. * hz.grad[0, 1])
        self.assertEqual(int(hz.grad[0, 2:].count_nonzero()), 0)

    def test_phone_edge_requires_valid_evidence(self):
        config, batch, output = objective_fixture(6)
        i = STATE_INDEX['hf_harmonic_db_0']
        batch['state_weight'][..., i] = 1.
        batch['state_target'][0, 3:, i] = .12
        def cost():
            return float(supervised_objectives(output, batch, config)['hf_energy'].detach())
        original = cost()
        batch['mel2ph'] = torch.tensor([[1, 1, 1, 2, 2, 2]])
        self.assertGreater(cost(), original)
        batch['phone_mask'] = torch.tensor([[True, True, False, True, True, True]])
        self.assertAlmostEqual(cost(), original, places=7)
