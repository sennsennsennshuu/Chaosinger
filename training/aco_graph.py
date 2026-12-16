"""Heun 速度网络的单卡 CUDA 图重放。每个桶只有一份激活工作区，绝不跨步复用数值。"""
from copy import deepcopy

import torch
from torch.nn import functional as F

from training.var_packed import _Layout


class _Replay(torch.autograd.Function):
    """显式传入训练参数，反向直接交回 VJP，不写全局 .grad 或私有优化器。"""

    @staticmethod
    def forward(ctx, graph, layout, x, condition, *weights):
        ctx.graph, ctx.layout = graph, layout
        ctx.save_for_backward(x, condition, *weights)
        ctx.rng = torch.cuda.get_rng_state(x.device)
        graph.bind(layout)
        graph.copy(x, condition)
        graph.forward.replay()
        # 每个速度调用都会改写静态显存，所有活到下一次调用的值必须拥有自己的存储。
        return graph.output.clone()

    @staticmethod
    def backward(ctx, dy):
        graph = ctx.graph
        x, condition = ctx.saved_tensors[:2]
        graph.bind(ctx.layout)
        graph.copy(x, condition)
        graph.dy.copy_(dy)
        # 用同一随机起点重算。重算只读那次前向的种子，不能推进训练流或重用旧掩码。
        with torch.random.fork_rng(devices=[x.device]):
            torch.cuda.set_rng_state(ctx.rng, x.device)
            graph.forward.replay()
            graph.backward.replay()
        # 未复制的静态梯度不能直接交给 AccumulateGrad；下一次重放会覆盖它。
        dx, dc, *dw = graph.gradients
        return (None, None, dx.clone(), dc.clone() if ctx.needs_input_grad[3] else None,
                *torch._foreach_mul(dw, 1.))


class _VelocityGraph:
    """只录制六层重复块；不同 Heun 时刻的输入、粗谱、时间和输出投影仍在外部计算。"""
    def __init__(self, layers, layout, x, condition):
        self.plan = layout
        self.weights = tuple(layers.parameters())
        # 原模型的叶子已在主流参与单步 Flow 匹配。录图流用自己的叶子、共享
        # 原参数的存储地址，避免跨流复用 AccumulateGrad 或冻结某一时刻的权重。
        self.layers = deepcopy(layers, {id(p): torch.nn.Parameter(p.detach()) for p in self.weights})
        self.leaves = tuple(self.layers.parameters())
        self.x = x.detach().clone().requires_grad_()
        self.condition = condition.detach().clone().requires_grad_()
        self.dy = torch.ones_like(self.x)
        self.forward = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        # 单独流预热真实算子，录制前恢复训练 RNG。关闭 autocast 权重缓存：
        # 录图必须包含每次从当前 FP32 参数转换的操作，不能绑定某一步的 BF16 副本。
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.random.fork_rng(devices=[x.device]), torch.enable_grad(), torch.cuda.stream(stream):
            for _ in range(2):
                self._differentiate(self._evaluate())
            stream.synchronize()
            with torch.cuda.graph(self.forward, stream=stream):
                self.output = self._evaluate()
            with torch.cuda.graph(self.backward, stream=stream):
                self.gradients = self._differentiate(self.output)
        torch.cuda.current_stream().wait_stream(stream)

    def _evaluate(self):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            y = self.x
            for layer in self.layers:
                y = self.plan.block(layer, y, self.condition)
            return y

    def _differentiate(self, y):
        return torch.autograd.grad(y, (self.x, self.condition, *self.leaves), self.dy)

    def copy(self, x, condition):
        self.x.copy_(x)
        self.condition.copy_(condition)

    def bind(self, layout):
        if getattr(self, 'active', None) is layout:
            return
        for field in ('row', 'cu', 'conv_pos', 'cos', 'sin'):
            getattr(self.plan, field).copy_(getattr(layout, field))
        self.active = layout

    def __call__(self, layout, x, condition):
        return _Replay.apply(self, layout, x, condition, *self.weights)


def _padded_layout(plan, size, radius):
    """补齐部分是一句独立的虚拟句；变长注意力和卷积均与两句真实输入隔离。"""
    packed = object.__new__(_Layout)
    packed.count, packed.length = 3, size
    pad = size - plan.row.numel()
    packed.row = F.pad(plan.row, (0, pad), value=2)
    packed.cu = F.pad(plan.cu, (0, 1), value=size)
    packed.conv_pos = torch.arange(size, device=plan.row.device) + radius * packed.row
    packed.conv_size = size + 2 * radius
    packed.cos = F.pad(plan.cos, (0, 0, 0, 0, 0, pad), value=1.)
    packed.sin = F.pad(plan.sin, (0, 0, 0, 0, 0, pad))
    return packed


class VelocityGraphs:
    """只为常用双句桶驻留录图，超过最长桶的完整乐句交回紧凑重算。"""
    def __init__(self, sizes):
        self.sizes = tuple(sizes)
        self.graphs = {}

    def prepare(self, layers, *, device, width, state_dim):
        """在创建后台锁页线程之前录图，避免首次遇到新句长时与异步预取竞争。

        只走与真实双句相同的装桶流程，每桶保留一个隔离补齐帧。静态输入是
        FP32 残差与物理状态，层内仍由 BF16 autocast 决定投影精度。首个实批会
        重新绑定布局、输入和条件；预热不提交任何模型梯度或训练随机数。
        """
        with torch.random.fork_rng(devices=[device]), torch.enable_grad():
            for size in self.sizes:
                if size in self.graphs:
                    continue
                mask = torch.ones((2, size // 2), device=device, dtype=torch.bool)
                mask[0, -1] = False
                plan = _Layout(mask, layers[0].depthwise.padding[0], layers[0].attention, torch.bfloat16)
                x = torch.zeros((size - 1, width), device=device, dtype=torch.float32)
                self.for_plan(layers, plan, x.new_zeros(size - 1, state_dim))(x)
            torch.cuda.synchronize(device)
        if set(self.graphs) != set(self.sizes):
            raise RuntimeError('ACO 训练前 CUDA 录图未覆盖全部句长桶')

    def for_plan(self, layers, plan, condition):
        if plan.count != 2:
            return None
        n = plan.row.numel()
        size = next((k for k in self.sizes if k > n), None)
        if size is None:
            return None
        layout = _padded_layout(plan, size, layers[0].depthwise.padding[0])
        code = F.pad(condition, (0, 0, 0, size - n))
        def stack(x):
            padded = F.pad(x, (0, 0, 0, size - n))
            if size not in self.graphs:
                static = _padded_layout(plan, size, layers[0].depthwise.padding[0])
                self.graphs[size] = _VelocityGraph(layers, static, padded, code)
            return self.graphs[size](layout, padded, code)[:n]
        return stack
