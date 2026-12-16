"""仅用于单卡 VAR 的紧凑前向。输入和输出仍为原来的整批时轴。"""
import torch
from training.var_kernels import swiglu, attention
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class _Layout:
    """一批一次映射。帧位置取自原句，句间卷积隔离区永远是零。"""
    def __init__(self, mask, radius, attention, dtype):
        count, length = mask.shape
        row, pos = mask.nonzero(as_tuple=True)
        self.row = row
        self.flat = row * length + pos
        self.cu = F.pad(mask.sum(1, dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))
        self.length = length
        self.count = count
        self.conv_pos = torch.arange(row.numel(), device=mask.device) + radius * row
        self.conv_size = row.numel() + radius * (count - 1)
        # 保留每句从 0 起算的 RoPE 位置；各层频率由同一模型结构固定。
        theta = pos.float()[:, None] * attention.inv_frequency[None, :]
        self.cos = theta.cos().to(dtype)[:, None, :]
        self.sin = theta.sin().to(dtype)[:, None, :]

    def attention(self, layer, x):
        y = attention(layer.qkv(x), self.cos, self.sin, self.cu, self.length,
                            layer.dropout if layer.training else 0.)
        return layer.output(y.reshape(x.shape))

    def conv(self, layer, x):
        # 相邻两句各自最靠近的有效帧距离至少为 radius+1，卷积不跨界。
        padded = x.new_zeros(self.conv_size, x.shape[1]).index_copy_(0, self.conv_pos, x)
        result = layer(padded.T[None])[0].T
        return result.index_select(0, self.conv_pos)

    def residual(self, layer, x):
        # DropPath 每句独立采样，不能把整批当成一条长句。
        x = layer.drop(x)
        path = layer.drop_path
        if not path.training or path.probability == 0.:
            return x
        keep = 1. - path.probability
        gate = torch.rand((self.count, 1), device=x.device) < keep
        return x * gate.index_select(0, self.row).to(x.dtype) / keep

    def block(self, layer, x, condition):
        scale, shift = layer.modulation(condition.to(x.dtype)).chunk(2, -1)
        x = x * (1. + .25 * torch.tanh(scale)) + .25 * torch.tanh(shift)
        x = x + .5 * self.residual(layer, swiglu(layer.ff1, layer.norm_ff1(x)))
        x = x + self.residual(layer, self.attention(layer.attention, layer.norm_attn(x)))
        a, gate = layer.conv_in(layer.norm_conv(x)).chunk(2, -1)
        y = self.conv(layer.depthwise, a * gate.sigmoid())
        x = x + self.residual(layer, layer.conv_out(F.silu(y)))
        x = x + .5 * self.residual(layer, swiglu(layer.ff2, layer.norm_ff2(x)))
        return layer.norm_out(x)


def packed_forward(model, batch, *, limit=20900):
    model._validate(batch)
    mask = batch['frame_mask']
    # 仅末端补零的帧轴可紧凑化；内部有空洞时保持原坐标，整批走原路径。
    if (mask[:, 1:] & ~mask[:, :-1]).any():
        return model.predict(batch)
    content, duration = model.encode_score(batch)
    seed = model.prior.encode(content, mask)
    initial = model._realize(model.prior.project(seed, mask), batch)
    layers = (*model.planner.layers, *model.refiner.layers)
    plan = _Layout(mask, layers[0].depthwise.padding[0], layers[0].attention,
                   torch.get_autocast_dtype(seed.device.type)
                   if torch.is_autocast_enabled(seed.device.type) else seed.dtype)
    x = seed.flatten(0, 1).index_select(0, plan.flat)
    cond = initial['state'].flatten(0, 1).index_select(0, plan.flat).to(x.dtype)
    # 依据有效帧总数决定保留激活的层数，超预算的层保留原非重入重算及 RNG 恢复。
    keep = len(layers) * max(0, limit - max(0, x.shape[0] - 24000) // 4) // x.shape[0]
    for i, layer in enumerate(layers):
        if i >= keep and model.training and torch.is_grad_enabled():
            x = checkpoint(plan.block, layer, x, cond, use_reentrant=False)
        else:
            x = plan.block(layer, x, cond)
    hidden = x.new_zeros(mask.numel(), x.shape[-1]).index_copy_(0, plan.flat, x).view_as(seed)
    result = model._realize(model.prior.project(hidden, mask), batch)
    result.update(log_duration=duration, duration_logits=duration,
        durations=torch.expm1(duration.float().clamp(0., 10.)).clamp_min(1e-4) * (batch['tokens'] != 0))
    return result
