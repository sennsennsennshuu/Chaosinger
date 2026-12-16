"""用正式音素编码器对照同一批输入的重算与保留，核对 dropout、全部梯度和峰值显存。"""
import statistics
import time
import torch
from basics.config import load_config
from modules.neural.blocks import SequenceStack


def run():
    cfg = load_config('configs/acoustic.yaml').model
    torch.manual_seed(271)
    enc = SequenceStack(cfg, cfg.encoder_layers).cuda().train()
    device = torch.device('cuda:0')
    sample = torch.randn(16, 160, cfg.hidden_size, device=device, requires_grad=True)
    lengths = torch.randint(23, 161, (16, 1), device=device)
    visible = torch.arange(160, device=device)[None] < lengths
    dy = torch.randn_like(sample)
    def step(recompute):
        torch.cuda.manual_seed(213)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            result = enc(sample, visible, checkpoint_layers=recompute)
        grads = torch.autograd.grad(result, (sample, *enc.parameters()), dy)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - start) * 1000.
        mem = (torch.cuda.max_memory_allocated() - before) / 2**20
        return result.detach(), grads, torch.cuda.get_rng_state(), dt, mem

    rows = []
    for _ in range(9):
        ref, grad, seed, base, low = step(True)
        out, vjp, after, fast, high = step(False)
        torch.testing.assert_close(ref, out, atol=0, rtol=0)
        assert torch.equal(seed, after)
        err = max(float((a - b).norm() / b.norm().clamp_min(.001)) for a, b in zip(vjp, grad))
        assert err < .001
        rows.append((base, fast, high - low, err))
    summary = [statistics.median(col) for col in zip(*rows[2:])]
    print('encoder_ms recompute/retain, extra_MiB, max_relative', summary, max(r[-1] for r in rows))
    return summary


if __name__ == '__main__':
    run()
