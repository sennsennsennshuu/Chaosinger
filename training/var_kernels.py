"""紧凑 VAR 的可选融合算子。未安装 Triton 时仍走 PyTorch 变长 CUDA 注意力。"""
import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def backend():
    """明确记录执行算法；切换 PyTorch/Triton 版本后不能冒充逐值续训。"""
    return {'attention': 'aten_flash_varlen', 'torch': str(torch.__version__),
            'pointwise': 'torch' if triton is None else 'triton-' + str(triton.__version__)}


if triton is not None:
    @triton.jit
    def _gate(AB, MASK, DY, RESULT, p_keep, WIDTH: tl.constexpr, BLOCK: tl.constexpr, BACKWARD: tl.constexpr):
        # 每行 2*WIDTH 个 BF16，先门后值。半精度舍入点与原 SwiGLU 对齐。
        group = tl.program_id(0)
        row, col = group // (WIDTH // BLOCK), group % (WIDTH // BLOCK)
        offset = col * BLOCK + tl.arange(0, BLOCK)
        i = row * WIDTH + offset
        j = row * (2 * WIDTH) + offset
        a = tl.load(AB + j).to(tl.float32)
        b = tl.load(AB + j + WIDTH).to(tl.float32)
        keep = tl.load(MASK + i).to(tl.int1)
        prob = tl.sigmoid(a)
        silu = (a * prob).to(tl.bfloat16).to(tl.float32)
        if BACKWARD:
            grad = tl.load(DY + i).to(tl.float32)
            grad = tl.where(keep, grad / p_keep, 0.).to(tl.bfloat16).to(tl.float32)
            da = (grad * b).to(tl.bfloat16).to(tl.float32)
            tl.store(RESULT + j, da * prob * (1. + a * (1. - prob)))
            tl.store(RESULT + j + WIDTH, grad * silu)
        else:
            gated = (silu * b).to(tl.bfloat16).to(tl.float32)
            tl.store(RESULT + i, tl.where(keep, gated / p_keep, 0.))

    @triton.jit
    def _rotate_pair(X, C, S, OQ, OK, V, WIDTH: tl.constexpr, INVERSE: tl.constexpr, BLOCK: tl.constexpr):
        # 共用每帧 32 个正余弦。前向将 Q/K 旋转并连续写出；反向以转置旋转写回一整块 dQKV。
        row = tl.program_id(0)
        d = tl.arange(0, BLOCK)
        r = row * 32 + d % 32
        cc = tl.load(C + r, mask=d < WIDTH // 2, other=0.).to(tl.float32)
        ss = tl.load(S + r, mask=d < WIDTH // 2, other=0.).to(tl.float32)
        src = row * (3 * WIDTH) + d * 2
        dst = row * WIDTH + d * 2
        for index in tl.static_range(2):
            if index == 0:
                ptr = OQ + dst
            else:
                ptr = OK + dst
            if INVERSE:
                read = ptr
                write = X + src + index * WIDTH
                sn = -ss
            else:
                read = X + src + index * WIDTH
                write = ptr
                sn = ss
            a = tl.load(read, mask=d < WIDTH // 2, other=0.).to(tl.float32)
            b = tl.load(read + 1, mask=d < WIDTH // 2, other=0.).to(tl.float32)
            # 与逐算子 RoPE 一致，两个乘积各自先舍入至 BF16。
            x = (a * cc).to(tl.bfloat16).to(tl.float32) - (b * sn).to(tl.bfloat16).to(tl.float32)
            y = (a * sn).to(tl.bfloat16).to(tl.float32) + (b * cc).to(tl.bfloat16).to(tl.float32)
            tl.store(write, x, mask=d < WIDTH // 2)
            tl.store(write + 1, y, mask=d < WIDTH // 2)
        if INVERSE:
            v = tl.load(V + dst, mask=d < WIDTH // 2, other=0.)
            w = tl.load(V + dst + 1, mask=d < WIDTH // 2, other=0.)
            tl.store(X + src + (2 * WIDTH), v, mask=d < WIDTH // 2)
            tl.store(X + src + (2 * WIDTH) + 1, w, mask=d < WIDTH // 2)


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ab, p):
        # 正式两版扩展后每侧分别为 1536、3072；每个块固定处理 512 个元素。
        width = ab.shape[1] // 2
        out = ab.new_empty((len(ab), width))
        mask = torch.empty_like(out, dtype=torch.bool).bernoulli_(1. - p)
        ctx.save_for_backward(ab, mask)
        ctx.keep = 1. - p
        _gate[(out.numel() // 512,)](ab, mask, out, out, ctx.keep, width, 512, False,
                                     enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, dy):
        ab, mask = ctx.saved_tensors
        grad = torch.empty_like(ab)
        _gate[(dy.numel() // 512,)](ab, mask, dy.contiguous(), grad, ctx.keep,
                                    dy.shape[1], 512, True, enable_fp_fusion=False)
        return grad, None


def swiglu(layer, x):
    if (triton is None or not x.is_cuda or not layer.training
            or layer.expand.out_features % 1024 or layer.dropout.p >= 1.):
        return layer(x)
    ab = layer.expand(x)
    if ab.dtype != torch.bfloat16 or ab.ndim != 2 or not ab.is_contiguous():
        a, b = ab.chunk(2, -1)
        return layer.project(layer.dropout(F.silu(a) * b))
    return layer.project(_Gate.apply(ab, layer.dropout.p))


def _rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class _Flash(torch.autograd.Function):
    """PyTorch 变长接口显式传回 dropout 随机状态，反向与前向使用相同掩码。"""
    @staticmethod
    def forward(ctx, q, k, v, cu, longest, prob):
        y, lse, seed, offset, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu, cu, longest, longest, prob, False, False)
        ctx.save_for_backward(q, k, v, y, lse, cu, seed, offset)
        ctx.spec = longest, prob
        return y

    @staticmethod
    def backward(ctx, dy):
        q, k, v, y, lse, cu, seed, offset = ctx.saved_tensors
        longest, prob = ctx.spec
        grads = torch.ops.aten._flash_attention_backward(
            dy.contiguous(), q, k, v, y, lse, cu, cu, longest, longest, prob, False, seed, offset)
        return *grads, None, None, None


class _Rotary(torch.autograd.Function):
    """融合 Q/K 的位置旋转；V 原样传递，反向把三个梯度写进同一张量。"""
    @staticmethod
    def forward(ctx, qkv, cosine, sine):
        width = qkv.shape[1] // 3
        q = qkv.new_empty((len(qkv), width // 64, 64))
        k = torch.empty_like(q)
        v = qkv[:, 2 * width:].view_as(q)
        block = triton.next_power_of_2(width // 2)
        _rotate_pair[(len(q),)](qkv, cosine, sine, q, k, v, width, False, block, enable_fp_fusion=False)
        ctx.save_for_backward(cosine, sine)
        ctx.spec = width, block
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        cosine, sine = ctx.saved_tensors
        width, block = ctx.spec
        grad = dq.new_empty((len(dq), 3 * width))
        _rotate_pair[(len(dq),)](grad, cosine, sine, dq.contiguous(), dk.contiguous(),
                                dv.contiguous(), width, True, block, enable_fp_fusion=False)
        return grad, None, None


def attention(qkv, cosine, sine, cu, longest, prob):
    head_dim = cosine.shape[-1] * 2
    if (triton is not None and qkv.is_cuda and qkv.dtype == torch.bfloat16
            and head_dim == 64 and qkv.is_contiguous() and cosine.is_contiguous()
            and sine.is_contiguous() and qkv.shape[1] in (3 * 384, 3 * 768)):
        q, k, v = _Rotary.apply(qkv, cosine, sine)
    else:
        q, k, v = qkv.reshape(len(qkv), 3, -1, head_dim).unbind(1)
        q, k = _rotate(q, cosine, sine), _rotate(k, cosine, sine)
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        return _Flash.apply(q, k, v, cu, longest, prob)
    # CPU/FP32 仅用于正确性核对，分句 SDPA 禁止跨句注意，不伪报 GPU 后端。
    bounds = cu.tolist()
    return torch.cat([F.scaled_dot_product_attention(
        q[a:b].transpose(0, 1), k[a:b].transpose(0, 1), v[a:b].transpose(0, 1),
        dropout_p=prob).transpose(0, 1) for a, b in zip(bounds, bounds[1:])])
