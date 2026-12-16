"""图重放同形异长句、参数更新、随机数、全量参数 VJP 与跨反向边界的隔离。"""
import unittest

import torch
from torch.nn import functional as F

from basics.config import load_config
from modules.neural.flow import ResidualFlow
from training.aco_graph import VelocityGraphs, _padded_layout
from training.var_packed import _Layout


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                     and torch.backends.cuda.is_flash_attention_available(), '需要 BF16 CUDA')
class GraphTests(unittest.TestCase):
    def test_vjp_after_rebucket_and_weight_change(self):
        torch.manual_seed(782)
        cfg = load_config('configs/acoustic.yaml')
        cfg.model.flow_layers = 2
        layers = ResidualFlow(cfg.model, cfg.audio['num_mels']).cuda().sequence.layers
        for layer in layers:
            torch.nn.init.normal_(layer.modulation.weight, std=.02)
        width = cfg.model.hidden_size
        cache = VelocityGraphs((256,))
        # 先录制占位布局，真实重放须替换它。录图既不能消耗随机流，也不能写入模型梯度。
        rng = torch.cuda.get_rng_state()
        cache.prepare(layers, device=torch.device('cuda:0'), width=width, state_dim=32)
        self.assertTrue(torch.equal(rng, torch.cuda.get_rng_state()))
        self.assertTrue(all(p.grad is None for p in layers.parameters()))
        args = []
        for a, b in ((95, 51), (48, 103)):
            mask = torch.arange(106, device='cuda')[None] < torch.tensor([[a], [b]], device='cuda')
            plan = _Layout(mask, layers[0].depthwise.padding[0], layers[0].attention, torch.bfloat16)
            x = torch.randn(a + b, width, device='cuda', requires_grad=True)
            code = torch.randn(a + b, 32, device='cuda', requires_grad=True)
            args.append((plan, x, code, torch.randn_like(x)))
        def run(use_graph):
            torch.cuda.manual_seed(235)
            results, leaves = [], []
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                for plan, x, code, dy in args:
                    if use_graph:
                        y = cache.for_plan(layers, plan, code)(x)
                    else:
                        p = _padded_layout(plan, 256, layers[0].depthwise.padding[0])
                        c = F.pad(code, (0, 0, 0, 256-len(x)))
                        y = F.pad(x, (0, 0, 0, 256-len(x)))
                        for layer in layers:
                            y = p.block(layer, y, c)
                        y = y[:len(x)]
                    leaves.extend([x, code])
                    results.append(y)
            grads = torch.autograd.grad(results, (*leaves, *layers.parameters()), [t[3] for t in args])
            return tuple(y.detach() for y in results), grads, torch.cuda.get_rng_state()
        # 同一个桶先后服务两组不同句长，反向按相反顺序回到上组映射。
        for _ in range(2):
            ref, vjp, seed = run(False)
            actual, replay, state = run(True)
            self.assertTrue(torch.equal(seed, state))
            for a, b in zip(actual, ref):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
            for i, (a, b) in enumerate(zip(replay, vjp)):
                error = (a - b).norm() / b.norm().clamp_min(.01)
                self.assertLess(float(error), .003, (i, a.shape))
            with torch.no_grad():
                layers[0].ff1.project.weight.add_(.002)
        self.assertEqual(len(cache.graphs), 1)


if __name__ == '__main__':
    unittest.main()
