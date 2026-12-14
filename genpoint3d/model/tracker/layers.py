import math

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch import nn


sparse_attention = torch.compile(flex_attention)


def zero_init(layer, almost=True):
    if almost:
        nn.init.normal_(layer.weight, std=1e-4)
    else:
        nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def posenc(x, lo=-2, hi=14):
    scales = 2.0 ** torch.arange(lo, hi, device=x.device, dtype=x.dtype)
    xb = (x[..., None, :] * scales[:, None]).flatten(-2)
    return torch.cat([x, torch.sin(torch.cat([xb, xb + 0.5 * torch.pi], dim=-1))], dim=-1)


class RMSNorm(nn.RMSNorm):  # PyTorch's fused RMSNorm; models saved before it named the weight "scale"
    def __init__(self, dim):
        super().__init__(dim, eps=1e-6)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        if prefix + "scale" in state_dict:
            state_dict[prefix + "weight"] = state_dict.pop(prefix + "scale")
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x):
        return F.rms_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.eps)


class GEGLU(nn.Linear):
    def __init__(self, in_dim, out_dim):
        super().__init__(in_dim, out_dim * 2, bias=False)

    def forward(self, x):
        value, gate = super().forward(x).chunk(2, dim=-1)
        return value * F.gelu(gate)


def apply_rope(x, theta):
    d = theta.shape[-1]
    x1, x2, rest = x[..., :d], x[..., d:2 * d], x[..., 2 * d:]
    cos, sin = torch.cos(theta), torch.sin(theta)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest), dim=-1)


class RoPE(nn.Module):
    def __init__(self, head_dim, base=10000.0):
        super().__init__()
        half = head_dim // 2
        self.register_buffer("freqs", base ** (-torch.arange(half) / half))

    def forward(self, pos):
        with torch.autocast(device_type=pos.device.type, enabled=False):
            return (pos.float()[..., None] * self.freqs)[..., None, :, :]


class Attention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.scale = nn.Parameter(torch.full([num_heads], 10.0))
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(dim, dim * 2, bias=False)
        self.to_out = zero_init(nn.Linear(dim, dim, bias=False))

    def _split(self, x):
        b, n, _ = x.shape
        return x.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, context, theta=None, attn_mask=None):
        q = self._split(self.to_q(x))
        k, v = (self._split(t) for t in self.to_kv(context).chunk(2, dim=-1))
        q, k = F.normalize(q, dim=-1) * self.scale[None, :, None, None], F.normalize(k, dim=-1)
        if theta is not None:
            q, k = apply_rope(q, theta[..., -q.shape[-2]:, :]), apply_rope(k, theta)
        if isinstance(attn_mask, BlockMask):
            out = sparse_attention(q, k, v, block_mask=attn_mask, scale=1.0)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=1.0)
        return self.to_out(out.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_mult):
        super().__init__()
        self.norm_attn = RMSNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm_ff = RMSNorm(dim)
        self.ff_up = GEGLU(dim, dim * mlp_mult)
        self.ff_down = zero_init(nn.Linear(dim * mlp_mult, dim, bias=False))

    def forward(self, x, theta, earlier=None, attn_mask=None):
        h = self.norm_attn(x)
        context = h if earlier is None else torch.cat([self.norm_attn(earlier), h], 1)
        x = x + self.attn(h, context, theta=theta, attn_mask=attn_mask)
        return x + self.ff_down(self.ff_up(self.norm_ff(x)))


class CrossBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_mult):
        super().__init__()
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm_ff = RMSNorm(dim)
        self.ff_up = GEGLU(dim, dim * mlp_mult)
        self.ff_down = zero_init(nn.Linear(dim * mlp_mult, dim, bias=False))

    def forward(self, x, context, place=0):
        x = x + self.attn(self.norm_q(x) + place, self.norm_kv(context))
        return x + self.ff_down(self.ff_up(self.norm_ff(x)))


class FourierEmbedding(nn.Module):
    def __init__(self, in_dim, out_dim, std=16.0):
        super().__init__()
        self.register_buffer("freqs", torch.randn(in_dim, out_dim // 2) * std)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            proj = 2 * math.pi * (x.float() @ self.freqs)
            return torch.cat((proj.sin(), proj.cos()), dim=-1)
