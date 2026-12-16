"""验证两阶段训练条件、整批监督的有效域和验证隔离。"""
import unittest
import torch

from basics.contract import decode_state
from training.aco_quality import aligned_condition, batch_structure, endpoint_detail, frame_energy, paired_texture


class QualityTest(unittest.TestCase):
    def test_wave_level_restores_consonants_and_only_limits_excess_noise(self):
        from training.waveform_losses import relative_waveform_level
        # 模拟清音、高频不足、缺测孔洞、过响静音和低于真实底噪的静音。
        t = torch.arange(512) * (2. * torch.pi / 512)
        tone = torch.sin(t * 32)
        hiss = torch.sin(t * 97)
        hole = torch.full_like(t, float('nan'))
        reference = torch.cat([.04*tone + .018*hiss, hole, .0005*tone, .0005*tone])[None].requires_grad_()
        predicted = torch.cat([.04*tone + .003*hiss, hole, .01*tone, .0001*tone])[None].requires_grad_()
        mask = torch.tensor([[True, False, True, True]])
        loss = relative_waveform_level(predicted, reference, mask)
        loss.backward()
        self.assertIsNone(reference.grad)
        grad = predicted.grad.view(4, 512)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertLess(float(grad[0] @ hiss), 0.)
        self.assertGreater(float(grad[2] @ tone), 0.)
        self.assertEqual(float(grad[[1, 3]].abs().sum()), 0.)
        self.assertEqual(float(relative_waveform_level(reference, reference, mask)), 0.)

    def test_wave_level_never_differentiates_across_missing_audio(self):
        from training.waveform_losses import relative_waveform_level
        y = torch.randn(1, 512, generator=torch.Generator().manual_seed(300)) * .05
        mask = torch.tensor([[True, False, True]])
        actual = relative_waveform_level(torch.cat([.7*y, y, 1.6*y], 1), y.repeat(1, 3), mask)
        isolated = [relative_waveform_level(z*y, y, mask[:, :1]) for z in (.7, 1.6)]
        torch.testing.assert_close(actual, sum(isolated) / 2)
        self.assertEqual(float(relative_waveform_level(y, y*2., ~mask[:, :1])), 0.)

    def test_texture_preserves_direction_and_excludes_gaps(self):
        # 两个乐句响度互异，第二句中间有缺口；对调起伏方向时幅度相同也必须受罚。
        t = torch.arange(16, dtype=torch.float32)[None, :, None]
        y = (-4. + .4 * (t % 2)).expand(2, -1, 16).clone()
        mask = torch.ones(2, 16, dtype=torch.bool)
        mask[1, 7] = False
        y[1, 7] = float('nan')
        x = (-7.6 - y).requires_grad_()
        for final in (False, True):
            loss = paired_texture(x, y, mask, endpoint=final)
            grad, = torch.autograd.grad(loss, x)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(float(grad[~mask].abs().sum()), 0.)
            self.assertGreater(loss.item(), 0.)
            self.assertLess(paired_texture(x - grad, y, mask, endpoint=final).item(), loss.item())
            self.assertEqual(float(paired_texture(y, y, mask, endpoint=final)), 0.)
            self.assertEqual(float(paired_texture(x, y, ~torch.ones_like(mask), endpoint=final)), 0.)

    def test_texture_on_isolated_frames_and_clear_support(self):
        # 没有连续可听对时，平谱的不同响度只在明确标为清音时产生该项梯度。
        valid = torch.tensor([[True, False, True]])
        ref = torch.tensor([[[-3.], [float('nan')], [-5.]]]).expand(-1, -1, 16)
        x = torch.full_like(ref, -4., requires_grad=True)
        self.assertEqual(paired_texture(x, ref, valid).item(), 0.)
        clear = torch.tensor([[True, True, False]])
        grad, = torch.autograd.grad(paired_texture(x, ref, valid, clear=clear), x)
        self.assertLess(grad[0, 0].sum().item(), 0.)
        self.assertEqual(grad[0, 1:].abs().sum().item(), 0.)
        self.assertEqual(paired_texture(x[:, :1], ref[:, :1], valid[:, :1], endpoint=True).item(), 0.)

    def test_teacher_rows_can_reach_acoustic_training_without_truth_leak(self):
        """模拟可靠 F0、音频缺口及未知轴共存；保持同一整句采样来源。"""
        from types import SimpleNamespace
        from training.runner import Trainer
        count, frames = 64, 5
        mask = torch.ones(count, frames, dtype=torch.bool)
        measured = torch.ones(count, frames, 32)
        teacher = torch.full_like(measured, .25)
        c = SimpleNamespace(seed=45146, teacher_min_ratio=.2, teacher_hold_steps=0, teacher_decay_steps=1)
        def predict(b):
            n = b['frame_mask'].size(0)
            return dict(f0=torch.full((n, frames), 300.), voiced=mask[:n], state=teacher[:n])
        owner = SimpleNamespace(config=SimpleNamespace(training=c), global_step=50001, microbatch=50001,
                                rank=0, teacher=predict, teacher_device=torch.device('cpu'))
        b = dict(frame_mask=mask, audio_frame_mask=mask.clone(), voiced=mask, f0_mask=mask,
                 state_weight=measured.clone(), state_mask=measured.bool(), state_target=measured.clone(),
                 f0=torch.full((count, frames), 440.))
        b['state_mask'][:, 3, 9] = False
        b['state_target'][:, 3, 9] = float('nan')
        b['audio_frame_mask'][:, 1] = False
        before = torch.get_rng_state()
        for c.dataset_stage in ('pretrain', 'finetune'):
            train = Trainer.condition(owner, b)
            valid = Trainer.condition(owner, b, validation=True)
            torch.testing.assert_close(valid['condition_state'], teacher)
            self.assertTrue(torch.all(valid['condition_f0'] == 300.))
            self.assertTrue(torch.all(train['condition_f0'][:, 1] == 300.))
            self.assertTrue(torch.all(train['condition_state'][:, 3, 9] == .25))
            torch.testing.assert_close(train['condition_state'][:, 1], teacher[:, 1])
            pitched = train['condition_f0'][:, 0]
            self.assertEqual(set(pitched.tolist()), {300., 440.})
            self.assertTrue((pitched[:, None] == train['condition_f0'][:, 2:]).all())
            predicted = pitched == 300.
            torch.testing.assert_close(train['condition_state'][predicted], teacher[predicted])
            if c.dataset_stage == 'pretrain':
                first = train['condition_state']
            else:
                torch.testing.assert_close(train['condition_state'], first)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_only_measured_target_pitch_and_voicing(self):
        # 第 0 帧是前文，第 2 帧音高未知，第 3 帧是清音，第 4 帧无音频。
        frame = torch.ones(1, 5, dtype=torch.bool)
        teacher = torch.full((1, 5, 32), .25)
        batch = dict(frame_mask=frame, loss_frame_mask=frame.clone(), audio_frame_mask=frame.clone(),
                     f0=torch.tensor([[220., 440., float('nan'), 0., 330.]]), voiced=frame.clone(),
                     f0_mask=frame.clone(), voiced_mask=frame, state_weight=torch.ones_like(teacher),
                     state_target=torch.zeros_like(teacher), condition_state=teacher,
                     condition_f0=torch.full((1, 5), 300.), condition_voiced=frame)
        batch['loss_frame_mask'][0, 0] = False
        batch['audio_frame_mask'][0, 4] = False
        batch['f0_mask'][0, 2:4] = False
        batch['voiced'][0, 3] = False
        batch['state_weight'][0, 1, 3] = 0
        for stage in ('pretrain', 'finetune'):
            self.assertIs(aligned_condition(batch, stage=stage, validation=True), batch)
        got = aligned_condition(batch, stage='finetune', validation=False)
        pre = aligned_condition(batch, stage='pretrain', validation=False)
        for name in ('condition_state', 'condition_f0', 'condition_voiced'):
            torch.testing.assert_close(pre[name], got[name], rtol=0., atol=0.)
        self.assertEqual(got['condition_f0'].tolist(), [[300., 440., 300., 0., 300.]])
        self.assertEqual(got['condition_voiced'].tolist(), [[True, True, True, False, True]])
        q = got['condition_state']
        self.assertAlmostEqual(decode_state(q)['f0'][0, 1].item(), 440., places=3)
        self.assertEqual(q[0, 1, 3].item(), .25)
        torch.testing.assert_close(q[..., 5:], teacher[..., 5:])
        self.assertTrue((teacher == .25).all())

    def test_batch_structure_gradient_support_and_path_time(self):
        # 第 0 帧是只读前窗，第 3 帧故意填 NaN，最后一行无监督。
        mask = torch.tensor([[False, True, True, False, True]] * 3 + [[False] * 5])
        batch = dict(mel2ph=torch.tensor([[1, 2, 3, 4, 5]] * 4), voiced=mask,
                     state_weight=torch.ones(4, 5, 32))
        y = torch.zeros(4, 5, 128)
        y[:, 2, 64:] = 1.
        y[~mask] = float('nan')
        x = torch.zeros_like(y).masked_fill(~mask[..., None], float('nan')).requires_grad_()
        velocity = x.detach().clone().requires_grad_()
        flow = dict(predicted_velocity=velocity, expected_velocity=y.requires_grad_(),
                    time=torch.tensor([.4, .7, 1., .4]))
        aux, path = batch_structure(x, y, flow, batch, mask, 3.)
        (aux + path).backward()
        self.assertIsNone(y.grad)
        for grad in (x.grad, velocity.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(grad[~mask].count_nonzero(), 0)
            self.assertEqual(grad[:, 4].count_nonzero(), 0)
            self.assertLess(grad[0, 2, 80].item(), 0.)
            self.assertGreater(grad[0, 1, 80].item(), 0.)
        self.assertGreater(velocity.grad[0].abs().sum(), velocity.grad[1].abs().sum())
        self.assertEqual(velocity.grad[2].count_nonzero(), 0)
        self.assertGreater(x.grad[2].abs().sum(), 0)
        zero = sum(batch_structure(x, y, flow, batch, torch.zeros_like(mask), 3.))
        self.assertEqual(zero.item(), 0.)
        for grad in torch.autograd.grad(zero, (x, velocity)):
            self.assertEqual(grad.count_nonzero(), 0)

    def test_energy_preserves_peaks_and_cannot_borrow_gap_labels(self):
        from basics.config import Config
        cfg = Config()
        mask = torch.tensor([[True, True, False, True]])
        batch = dict(mel2ph=torch.tensor([[1, 2, 3, 4]]), voiced=mask, state_weight=torch.ones(1, 4, 32))
        # 两个频带的平均对数幅度相等，但峰值功率不同；平均谱形不能代替总能量。
        x = torch.zeros(1, 4, 128)
        y = torch.zeros_like(x)
        y[0, 0, ::2], y[0, 0, 1::2] = .2, -.2
        x[~mask] = y[~mask] = float('nan')
        x.requires_grad_()
        y.requires_grad_()
        cost = frame_energy(x, y, batch, mask, cfg)
        self.assertGreater(cost.item(), 0.)
        cost.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertIsNone(y.grad)
        self.assertLess(x.grad[0, 0].sum().item(), 0.)
        self.assertEqual(x.grad[0, 2:].count_nonzero(), 0)
        empty = torch.zeros_like(mask)
        zero = frame_energy(x, y, batch, empty, cfg)
        self.assertEqual(float(zero.detach()), 0.)
        self.assertEqual(torch.autograd.grad(zero, x)[0].count_nonzero(), 0)

    def test_training_and_validation_share_one_draw_but_not_extra_losses(self):
        from unittest.mock import patch
        from modules.neural.split import AcousticSinger
        from training.runner import _TrainingGraph
        from training.v3_data import collate_v3
        from test.test_v3_context import dataset, short_config, trainer_fixture
        # 固定同一模型、样本和步数，隔离耗时波形分支，直接验证正式训练图的条件。
        cfg = short_config('acoustic')
        cfg.training.oral_gain_probability = 0.
        batch = collate_v3([dataset(cfg)[(3, 1)]])
        owner = trainer_fixture(cfg)
        self.addCleanup(owner.close)
        owner.teacher = owner.vocoder = None
        owner.model = AcousticSinger(cfg, 5, 2, 1).train()
        owner.graph = owner.wrapped = _TrainingGraph(owner)
        owner.step, owner.microbatch = 10000, 10000
        draws = []
        base = None
        with patch('training.runner.coupled_waveform_objectives', return_value={'total': 0.}):
            for stage in ('pretrain', 'finetune'):
                cfg.training.dataset_stage = stage
                for validating in (False, True):
                    torch.manual_seed(222)
                    terms, output = owner.loss(batch, validation=validating)
                    draws.append(torch.get_rng_state())
                    if base is None:
                        base = output['flow_loss'].detach()
                    torch.testing.assert_close(output['flow_loss'], base, rtol=0., atol=0.)
                    for key, head in [('coarse_texture', owner.model.mel), ('coarse_energy', owner.model.mel),
                                      ('coarse_structure', owner.model.mel),
                                      ('flow_path_structure', owner.model.flow.output)]:
                        if validating:
                            self.assertNotIn(key, terms)
                        else:
                            grad, = torch.autograd.grad(terms[key], head.weight, retain_graph=True)
                            self.assertGreater(grad.abs().sum().item(), 0.)
        self.assertTrue(all(torch.equal(state, draws[0]) for state in draws))

    def test_detail_has_direction_and_no_hole_leakage(self):
        mask = torch.tensor([[True, True, False, True]])
        target = torch.tensor([[[-5., -4.], [-3., -2.], [float('nan')]*2, [-9., -9.]]])
        x = torch.full_like(target, -5., requires_grad=True)
        score = endpoint_detail(x, target, mask)
        grad, = torch.autograd.grad(score, x)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertEqual(grad[:, 2:].abs().sum().item(), 0.)
        self.assertLess(endpoint_detail(x - grad, target, mask).item(), score.item())
        self.assertEqual(endpoint_detail(target, target, mask).item(), 0.)
        self.assertEqual(endpoint_detail(x, target, torch.zeros_like(mask)).item(), 0.)
