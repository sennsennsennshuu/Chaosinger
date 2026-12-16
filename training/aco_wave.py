"""ACO 正式短窗波形损失图。单句独立前反向，不改变真实分析窗、频率或任何监督权重。"""
import torch
from . import waveform_losses as losses


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph, predicted, target, f0, voiced, mask):
        ctx.graph = graph
        ctx.save_for_backward(predicted, target, f0, voiced, mask)
        graph.bind(predicted, target, f0, voiced, mask)
        graph.forward.replay()
        # 所有有声载荷检查只同步一次，异常类型和先后顺序与原逐项计算相同。
        for kind, finite in zip(graph.kinds, graph.finite.tolist()):
            if not finite:
                losses._require_finite(kind)
        return graph.values.clone()

    @staticmethod
    def backward(ctx, grad):
        g = ctx.graph
        # 同一步的两条乐句共用静态显存，反向必须用本句的实际数据恢复激活。
        # 没有随机算子；外层决定各项权重和分母，这里原样接收全部七个上游梯度。
        g.bind(*ctx.saved_tensors)
        g.upstream.copy_(grad)
        g.forward.replay()
        g.backward.replay()
        length = ctx.saved_tensors[0].shape[1]
        return None, g.dx[:, :length].clone(), None, None, None, None


class WaveformGraph:
    """只允许单卡、单条、FP32 的冻结声码器训练窗；其他形状保留普通实现。"""

    def __init__(self, device, frames, sample_rate, hop):
        self.frames, self.sample_rate, self.hop = frames, sample_rate, hop
        self.x = torch.zeros(1, frames * hop, device=device, dtype=torch.float32, requires_grad=True)
        self.y = torch.zeros_like(self.x)
        self.f0 = self.x.new_full((1, frames), 220.)
        self.voiced = torch.ones_like(self.f0, dtype=torch.bool)
        self.mask = torch.ones_like(self.voiced)
        self.forward, self.backward = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.enable_grad(), torch.cuda.stream(stream), torch.autocast('cuda', enabled=False):
            for _ in range(2):
                values, _ = self._call()
                self.upstream = torch.ones_like(values)
                torch.autograd.grad(values, self.x, self.upstream)
            stream.synchronize()
            with torch.cuda.graph(self.forward, stream=stream):
                self.values, self.finite = self._call()
            with torch.cuda.graph(self.backward, stream=stream):
                self.dx, = torch.autograd.grad(self.values, self.x, self.upstream)
        torch.cuda.current_stream(device).wait_stream(stream)

    def _call(self):
        checks = []
        token = losses._capture_finite.set(checks)
        try:
            values = losses.waveform_objectives(self.x, self.y, self.f0, self.voiced, self.mask,
                                                sample_rate=self.sample_rate, hop=self.hop)
        finally:
            losses._capture_finite.reset(token)
        self.names = tuple(values)
        self.kinds = tuple(kind for kind, _ in checks)
        return torch.stack(tuple(values.values())), torch.stack([ok for _, ok in checks])

    @torch.no_grad()
    def bind(self, *args):
        # 补齐区必须为无效帧。STFT 和谐波统计要求整个分析窗有效，
        # 各项均按原掩码归一；补齐不会把右边缘变成新的可监督样本。
        for static, actual in zip((self.x, self.y, self.f0, self.voiced, self.mask), args):
            n = actual.shape[1]
            static[:, :n].copy_(actual)
            static[:, n:].zero_()

    def __call__(self, predicted, target, f0, voiced, frame_mask, *, sample_rate, hop):
        args = predicted, target, f0, voiced, frame_mask
        if (not torch.is_grad_enabled() or not predicted.requires_grad or torch.is_autocast_enabled('cuda')
                or (sample_rate, hop) != (self.sample_rate, self.hop)
                or any(v.device != self.x.device or v.ndim != 2 or v.shape[0] != 1 for v in args)
                or predicted.shape != target.shape or not 0 < frame_mask.shape[1] <= self.frames
                or predicted.shape[1] != frame_mask.shape[1] * hop
                or not f0.shape == voiced.shape == frame_mask.shape
                or not predicted.dtype == target.dtype == f0.dtype == torch.float32
                or not voiced.dtype == frame_mask.dtype == torch.bool):
            return losses.waveform_objectives(*args, sample_rate=sample_rate, hop=hop)
        return dict(zip(self.names, _Replay.apply(self, *args).unbind()))
