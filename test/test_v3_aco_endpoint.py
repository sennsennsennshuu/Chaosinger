"""完整 Heun 前后向、重算随机流与原模型回退契约。"""
import unittest

import torch

from basics.config import load_config
from modules.neural.flow import ResidualFlow
from test.test_v3_model import fixture_config
from training.aco_endpoint import install_endpoint


def _inputs(cfg, device):
    width, bins = cfg.model.hidden_size, cfg.audio['num_mels']
    def new(channels):
        return torch.randn(2, 31, channels, device=device, requires_grad=True)
    mask = torch.arange(31, device=device)[None] < torch.tensor([[31], [14]], device=device)
    return new(bins), new(width), new(32), mask, new(bins).detach()


def _vjp(flow, args):
    y = flow.endpoint(*args, steps=8)
    grad = torch.autograd.grad(y.float().square().mean(), (*args[:3], *flow.parameters()))
    return y.detach(), grad


class EndpointTests(unittest.TestCase):
    def test_fp32_full_vjp_padding_and_internal_gap(self):
        torch.manual_seed(214)
        cfg = fixture_config()
        flow = ResidualFlow(cfg.model, cfg.audio['num_mels']).train()
        args = _inputs(cfg, 'cpu')
        for layer in flow.sequence.layers:
            torch.nn.init.normal_(layer.modulation.weight, std=.03)
        keys = tuple(flow.state_dict())
        y, grad = _vjp(flow, args)
        install_endpoint(flow, limit=0)
        actual, derivatives = _vjp(flow, args)
        self.assertEqual(tuple(flow.state_dict()), keys)
        self.assertTrue((actual[~args[3]] == 0).all())
        torch.testing.assert_close(actual, y, rtol=2e-4, atol=1e-5)
        for expected, got in zip(grad, derivatives):
            torch.testing.assert_close(got, expected, atol=3e-6, rtol=3e-4)
        for g in derivatives[:3]:
            self.assertGreater(g.abs().sum(), 0.)
        args[3][0, 7] = False
        torch.testing.assert_close(flow.endpoint(*args), flow._aco_dense_integrate(*args), atol=0, rtol=0)
        with self.assertRaises(ValueError):
            flow.endpoint(*args, steps=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), '需要 BF16 CUDA')
    def test_cuda_real_width_rng_and_backward(self):
        torch.manual_seed(711)
        cfg = load_config('configs/acoustic.yaml')
        cfg.model.flow_layers = 2
        flow = ResidualFlow(cfg.model, cfg.audio['num_mels']).cuda()
        args = _inputs(cfg, 'cuda')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            flow.eval()
            expected = flow.endpoint(*args)
            install_endpoint(flow, limit=0)
            y = flow.endpoint(*args)
            self.assertLess((expected - y).abs().mean().item(), .009)
        flow.train()
        def replay(limit):
            install_endpoint(flow, limit=limit)
            torch.cuda.manual_seed(121)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                result, grad = _vjp(flow, args)
            return result, grad, torch.cuda.get_rng_state()
        first, saved, state = replay(10000)
        second, checked, replayed = replay(0)
        self.assertTrue(torch.equal(state, replayed))
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        for g, other in zip(saved, checked):
            torch.testing.assert_close(other, g, atol=2e-5, rtol=.02)
        for g in (checked[0], checked[1], checked[3]):
            self.assertGreater(g.abs().sum(), 0.)


if __name__ == '__main__':
    unittest.main()
