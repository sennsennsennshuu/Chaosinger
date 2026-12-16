"""ACO 紧凑训练的定向 CUDA 测试。只用两句短谱面，不读数据集或写入断点。"""
from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from basics.config import load_config
from modules.neural.split import AcousticSinger
from test.test_v3_model import fixture_batch
from training.aco_packed import install_packed
from training.aco_quality import batch_structure


def _fixture(*, gain=False):
    """保留正式宽度、头数、卷积和 FFN，缩短深度，保留两层独立身份注入。"""
    torch.manual_seed(731)
    cfg = load_config('configs/acoustic.yaml')
    m, t = cfg.model, cfg.training
    m.encoder_layers = m.state_layers = 1
    m.phonator_layers = m.flow_layers = 2
    m.gradient_checkpointing = False
    m.dropout = m.drop_path_rate = .1 if gain else 0.
    t.oral_gain_probability = 1. if gain else 0.
    cfg.loss.oral_gain_decoupling = .05
    t.aco_state_jitter_std_min = t.aco_state_jitter_std_max = .015 if gain else 0.
    model = AcousticSinger(cfg, 6, 3, 1).cuda().train()
    # 新模型的身份、物理调制和微观头都是零起点，必须赋非零值才可检出漏接。
    with torch.no_grad():
        for projection in (model.identity_acoustic, model.identity_flow, *model.identity_phonator,
                           model.source_filter):
            projection.weight.normal_(std=.01)
        for stack in (model.state_encoder, model.phonator, model.flow.sequence):
            for layer in stack.layers:
                layer.modulation.weight.normal_(std=.03)
    batch = fixture_batch(device='cuda', frames=37)
    mask = batch['frame_mask']
    mask[1, 17:] = False
    batch['speaker_strength'] = torch.tensor([0., .7], device='cuda')
    batch['voiced'] = mask.clone()
    batch['voiced'][0, 3:6] = False
    batch['f0'] = torch.full_like(batch['note_midi'], 330.)
    batch['state'] = torch.empty(*mask.shape, 32, device='cuda').uniform_(-.4, .4)
    batch['state_weight'] = torch.ones_like(batch['state'])
    visible = mask.clone()
    visible[:, :7] = False
    visible[0, 12] = False
    batch['loss_frame_mask'] = visible
    batch['mel'] = torch.randn(*mask.shape, cfg.audio['num_mels'], device='cuda')
    batch['mel'][~visible] = float('nan')
    return model, batch


def _match(model, batch, output, **kwargs):
    return model.flow.training_loss(batch['mel'], output['coarse_normalized_mel'],
        output['flow_hidden'], output['code'], batch['frame_mask'],
        loss_mask=batch['loss_frame_mask'], **kwargs)


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                     and torch.backends.cuda.is_flash_attention_available(), '需要 BF16 CUDA 变长注意力')
class PackedAcousticTests(unittest.TestCase):
    def assert_relative(self, actual, expected, tolerance, name):
        # 对真实非零梯度比较整体相对误差，避免固定绝对容差放过全零小梯度。
        self.assertEqual(actual.shape, expected.shape, name)
        self.assertEqual(actual.dtype, expected.dtype, name)
        self.assertGreater(expected.float().norm().item(), 0., name)
        error = (actual.float() - expected.float()).norm() / expected.float().norm()
        self.assertLess(error.item(), tolerance, name)

    def test_cuda_outputs_and_gradients_with_trained_identity(self):
        model, batch = _fixture()
        params = {
            'speaker': model.speaker.weight,
            'acoustic': model.identity_acoustic.weight,
            'state': model.state_encoder.layers[0].depthwise.weight,
            'film0': model.identity_phonator[0].weight,
            'film1': model.identity_phonator[1].weight,
            'phonator': model.phonator.layers[1].attention.qkv.weight,
            'identity_flow': model.identity_flow.weight,
            'flow': model.flow.sequence.layers[0].ff1.expand.weight,
            'time': model.flow.time.project[0].weight,
        }

        def run():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(batch)
                # 固定单步损失自己的抽样起点，不依赖不同注意力内核的随机数消耗量。
                torch.cuda.manual_seed(932)
                parts = _match(model, batch, out, return_components=True)
                aux, path = batch_structure(out['coarse_normalized_mel'], batch['mel'], parts,
                                             batch, batch['loss_frame_mask'], model.config.model.mel_std)
                loss = out['mel'].square().mean() + parts['loss'] + .1 * (aux + path)
                parts.update(coarse_structure=aux, flow_path_structure=path)
            return out, parts, torch.autograd.grad(loss, tuple(params.values()))

        expected, ref_parts, ref_grads = run()
        install_packed(model, limit=0)
        out, parts, grads = run()
        self.assertEqual(out.keys(), expected.keys())
        self.assertIs(out['state'], out['code'])
        self.assertIs(out['condition_state'], out['code'])
        for key, value in out.items():
            if key in ('state', 'code', 'condition_state', 'f0', 'voiced'):
                self.assertTrue(torch.equal(value, expected[key]), key)
            else:
                self.assert_relative(value, expected[key], .025, key)
            self.assertEqual(value[~batch['frame_mask']].count_nonzero().item(), 0, key)
        self.assertEqual(parts.keys(), ref_parts.keys())
        self.assertTrue(torch.equal(parts['time'], ref_parts['time']))
        for key in ('predicted_velocity', 'expected_velocity', 'loss', 'coarse_structure', 'flow_path_structure'):
            self.assert_relative(parts[key], ref_parts[key], .025, key)
        for name, actual, reference in zip(params, grads, ref_grads, strict=True):
            self.assert_relative(actual, reference, .065, name)

    def test_budget_counts_valid_rows_across_backbone_and_matching(self):
        model, batch = _fixture()
        layers = [*model.state_encoder.layers, *model.phonator.layers, *model.flow.sequence.layers]
        width = model.config.model.hidden_size
        frames = int(batch['frame_mask'].sum())
        calls = [[] for _ in layers]
        # 观察真实 QKV 输入：前向只能看见有效帧，反向只有超预算的层再次投影。
        for layer, observed in zip(layers, calls, strict=True):
            handle = layer.attention.qkv.register_forward_pre_hook(
                lambda _, args, seen=observed: seen.append(tuple(args[0].shape)))
            self.addCleanup(handle.remove)
        for keep in (0, 2, 4, 5):
            for observed in calls:
                observed.clear()
            # 为部分保留的两档额外给半层预算，必须留给下一整层重算。
            budget = keep + .5 if 0 < keep < len(layers) else keep
            limit = frames * width * budget / (21 * 384)
            install_packed(model, limit=limit)
            model.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(batch)
                loss = _match(model, batch, out)
            loss.backward()
            for index, observed in enumerate(calls):
                self.assertEqual(observed, [(frames, width)] * (1 if index < keep else 2),
                                 (keep, index))

    def test_gain_replays_jitter_and_dropout_through_checkpoint(self):
        model, batch = _fixture(gain=True)
        install_packed(model, limit=0)
        original = batch['state'].clone()

        def zero_gain(state, batch, voiced, *, max_db):
            # 零增益仍给正权重，强制实际执行第二路以隔离所有随机扰动。
            return {'state': state, 'log_gain': state.new_zeros(len(state), 1, 1),
                    'gain_db': state.new_zeros(len(state)), 'weight': batch['loss_frame_mask'].float()}

        before = torch.cuda.get_rng_state()
        with patch('modules.neural.oral_gain.controlled_gain_intervention', side_effect=zero_gain), \
                patch.object(model, '_sample_state_jitter', wraps=model._sample_state_jitter) as sample, \
                torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(batch)
        self.assertEqual(sample.call_count, 1)
        self.assertTrue(torch.equal(batch['state'], original))
        valid = batch['frame_mask']
        self.assertTrue(torch.equal(out['code'][valid][:, :5], original[valid][:, :5]))
        self.assertFalse(torch.equal(out['code'][valid][:, 5:], original[valid][:, 5:]))
        self.assertTrue(torch.equal(out['mel'], out['oral_gain']['mel']))
        after = torch.cuda.get_rng_state()
        out['oral_gain']['mel'].square().mean().backward()
        grad = model.phonator.layers[0].attention.qkv.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        self.assertTrue(torch.equal(after, torch.cuda.get_rng_state()))
        # fork_rng 退出后，外部观察到的随机数进度应与仅执行未干预分支相同。
        model.config.training.oral_gain_probability = 0.
        torch.cuda.set_rng_state(before)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            single = model(batch)
        self.assertTrue(torch.equal(out['mel'], single['mel']))
        self.assertTrue(torch.equal(after, torch.cuda.get_rng_state()))

    def test_single_step_preserves_supervision_and_backbone_gradient(self):
        model, batch = _fixture()
        flow = model.flow
        mask, visible = batch['frame_mask'], batch['loss_frame_mask']
        # 故意在未监督的前文、句中和补齐处填 NaN。只有完整可见时轴
        # 能参与模型，目标缺失的可见帧仍须通过条件传递间接梯度。
        coarse = torch.randn_like(batch['mel'], requires_grad=True)
        hidden = torch.randn(*mask.shape, model.config.model.hidden_size, device='cuda', requires_grad=True)
        code = batch['state'].requires_grad_()
        args = batch['mel'], coarse, hidden, code, mask
        state = torch.cuda.get_rng_state()

        def run(scale):
            torch.cuda.set_rng_state(state)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                result = flow.training_loss(*args, loss_mask=visible, return_components=True,
                                            backbone_grad=scale)
            grads = torch.autograd.grad(result['loss'], (result['predicted_velocity'], hidden,
                                        code, coarse), allow_unused=True)
            return result, grads

        ref, _ = run(1.)
        install_packed(model, limit=0)
        actual, (direct, dh, dc, dcoarse) = run(1.)
        self.assertIsNone(dcoarse)
        self.assertTrue(torch.isfinite(actual['loss']))
        for key in ('expected_velocity', 'time'):
            self.assertTrue(torch.equal(ref[key], actual[key]), key)
        self.assertEqual(actual['predicted_velocity'][~mask].count_nonzero().item(), 0)
        self.assertEqual(direct[~visible].count_nonzero().item(), 0)
        self.assertGreater(direct[visible].abs().sum().item(), 0.)
        _, (_, half_h, half_c, _) = run(.5)
        for grad, half in ((dh, half_h), (dc, half_c)):
            self.assertGreater(grad[mask & ~visible].abs().sum().item(), 0.)
            self.assertEqual(grad[~mask].count_nonzero().item(), 0)
            torch.testing.assert_close(half, grad * .5, atol=1.e-7, rtol=1.e-4)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            empty = flow.training_loss(*args, loss_mask=torch.zeros_like(mask))
            self.assertEqual(empty.item(), 0.)
            # 单独监督第一句，第二句连间接梯度也必须为零，验证压紧后的
            # 变长注意力和带偏置卷积均未跨过句界。
            first = visible.clone()
            first[1] = False
            isolated = flow.training_loss(*args, loss_mask=first)
            with self.assertRaisesRegex(ValueError, '有效监督'):
                flow.training_loss(*args)
            for invalid in (visible.float(), visible[:, :-1], visible.cpu()):
                with self.assertRaisesRegex(ValueError, 'loss_mask'):
                    flow.training_loss(*args, loss_mask=invalid)
            with self.assertRaisesRegex(ValueError, '时轴形状'):
                flow.training_loss(args[0][:, :-1], *args[1:])
        isolated_grad, = torch.autograd.grad(isolated, hidden)
        self.assertGreater(isolated_grad[0].abs().sum().item(), 0.)
        self.assertEqual(isolated_grad[1].count_nonzero().item(), 0)

    def test_dense_fallback_and_integrator_are_unchanged(self):
        model, batch = _fixture()
        flow = model.flow
        original = model.render_external, flow.training_loss
        methods = flow.velocity, flow.integrate, flow.endpoint, flow.sequence.forward
        keys = tuple(model.state_dict())
        params = tuple(map(id, model.parameters()))
        install_packed(model, limit=8)
        install_packed(model, limit=0)
        self.assertEqual(methods, (flow.velocity, flow.integrate, flow.endpoint, flow.sequence.forward))
        self.assertEqual(keys, tuple(model.state_dict()))
        self.assertEqual(params, tuple(map(id, model.parameters())))
        mask = batch['frame_mask']
        args = batch, batch['f0'], batch['voiced'], batch['state']
        for case in ('eval', 'no_grad', 'fp32', 'hole', 'left_padding'):
            model.train(case != 'eval')
            mask[0, 0] = case != 'left_padding'
            mask[0, 9] = case != 'hole'
            with self.subTest(case=case), torch.set_grad_enabled(case != 'no_grad'), \
                    torch.autocast('cuda', dtype=torch.bfloat16, enabled=case != 'fp32'), \
                    patch('training.aco_packed._Layout', side_effect=AssertionError('应回退原方法')):
                expected = original[0](*args)
                actual = model(batch)
                for key, value in expected.items():
                    self.assertTrue(torch.equal(value, actual[key]), (case, key))
                state = torch.cuda.get_rng_state()
                ref = original[1](batch['mel'], actual['coarse_normalized_mel'], actual['flow_hidden'],
                                  actual['code'], mask, loss_mask=batch['loss_frame_mask'])
                torch.cuda.set_rng_state(state)
                self.assertTrue(torch.equal(ref, _match(model, batch, actual)))

    def test_render_checks_and_explicit_endpoint_noise(self):
        model, batch = _fixture()
        install_packed(model, limit=0)
        f0, voiced, state = batch['f0'], batch['voiced'], batch['state']
        with torch.autocast('cuda', dtype=torch.bfloat16):
            with self.assertRaisesRegex(ValueError, 'F0'):
                model(batch, f0 * 0., voiced, state)
            with self.assertRaisesRegex(ValueError, '32维'):
                model(batch, f0, voiced.float(), state)
            with self.assertRaisesRegex(ValueError, '编码状态'):
                model(batch, f0, voiced, state + 2.)
            with self.assertRaisesRegex(ValueError, 'state_jitter'):
                model.render_external(batch, f0, voiced, state, state_jitter=state[:, :-1])
            with self.assertRaisesRegex(ValueError, 'noise'):
                model(batch, steps=1)
            noise = torch.randn_like(batch['mel'])
            out = model(batch, noise=noise, steps=1)
            ref = model.flow.endpoint(out['coarse_normalized_mel'], out['flow_hidden'],
                                      out['code'], batch['frame_mask'], noise, steps=1)
            self.assertTrue(torch.equal(ref, out['normalized_mel']))


if __name__ == '__main__':
    unittest.main()
