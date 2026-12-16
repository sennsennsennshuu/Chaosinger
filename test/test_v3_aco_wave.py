"""逐项比较变长波形窗的实际监督和梯度；两句共用一张图，反向顺序不同。"""
import unittest
import torch
from training.aco_wave import WaveformGraph
from training.waveform_losses import waveform_objectives


@unittest.skipUnless(torch.cuda.is_available(), '需要 CUDA')
class WaveformGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = WaveformGraph(torch.device('cuda:0'), 86, 44100, 512)

    def test_variable_lengths_and_vjp(self):
        torch.manual_seed(193)
        inputs = []
        for n in [86, 44, 71, 53]:
            x = (torch.randn(1, n * 512, device='cuda') * .1).requires_grad_()
            y = torch.randn_like(x) * .2
            f = torch.rand(1, n, device='cuda') * 320 + 110.
            m = torch.ones_like(f, dtype=torch.bool)
            v = m.clone()
            if n == 71:
                v[:, 9:12] = False
                m[:, 49] = False
            if n == 53:
                v.zero_()
            inputs.append((x, y, f, v, m))

        def run(fn):
            terms = [fn(*row, sample_rate=44100, hop=512) for row in inputs]
            # 用不同上游权重同时反传，覆盖同一输出槽被下一句覆盖的情况。
            total = sum((j + 1) * sum((i + .25) * loss for i, loss in enumerate(row.values()))
                        for j, row in enumerate(terms))
            return terms, torch.autograd.grad(total, [row[0] for row in inputs])

        before, grad = run(waveform_objectives)
        after, vjp = run(self.graph)
        for ref, result, dx, actual in zip(before, after, grad, vjp):
            self.assertEqual(set(ref), set(result))
            for name in ref:
                torch.testing.assert_close(result[name], ref[name], atol=2e-6, rtol=2e-5)
            err = float((actual - dx).norm() / dx.norm().clamp_min(1e-6))
            self.assertLess(err, .0002)

    def test_errors_do_not_escape_or_contaminate_next_window(self):
        f = torch.full((1, 50), 220., device='cuda')
        v = torch.ones_like(f, dtype=torch.bool)
        m = v.clone()
        x = torch.randn(1, 50 * 512, device='cuda', requires_grad=True)
        y = torch.randn_like(x)
        bad = torch.full_like(x, float('nan'), requires_grad=True)
        with self.assertRaises(FloatingPointError):
            self.graph(bad, y, f, v, m, sample_rate=44100, hop=512)
        with self.assertRaises(ValueError):
            self.graph(x, bad.detach(), f, v, m, sample_rate=44100, hop=512)
        result = self.graph(x, y, f, v, m, sample_rate=44100, hop=512)
        self.assertTrue(torch.isfinite(sum(result.values())))


if __name__ == '__main__':
    unittest.main()
