import math

import torch
import torch.nn.functional as F
from torch import nn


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


def rms_norm(x, scale, eps=1e-6):
    inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True, dtype=torch.float32) + eps).to(x.dtype)
    return x * inv * scale.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return rms_norm(x, self.scale)


class AdaRMSNorm(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.linear = zero_init(nn.Linear(cond_dim, dim, bias=False))

    def forward(self, x, cond):
        return rms_norm(x, self.linear(cond) + 1.0)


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
    def __init__(self, head_dim, num_heads, n_axes=1, max_freq=10.0):
        super().__init__()
        per_axis = (head_dim // 2) // n_axes
        n = num_heads * per_axis
        freqs = torch.linspace(math.log(math.pi), math.log(max_freq * math.pi), n + 1)[:-1].exp()
        self.register_buffer("freqs", freqs.view(per_axis, num_heads).T.contiguous()[None].repeat(n_axes, 1, 1))

    def forward(self, pos):
        with torch.autocast(device_type=pos.device.type, enabled=False):
            theta = pos.float()[..., None, None] * self.freqs
        return theta.movedim(-2, -3).flatten(-2).transpose(-3, -2)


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
        s = self.scale[None, :, None, None].sqrt()
        q, k = F.normalize(q, dim=-1) * s, F.normalize(k, dim=-1) * s
        if theta is not None:
            q, k = apply_rope(q, theta), apply_rope(k, theta)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=1.0)
        return self.to_out(out.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_mult, cond_dim):
        super().__init__()
        self.norm_attn = AdaRMSNorm(dim, cond_dim)
        self.attn = Attention(dim, num_heads)
        self.norm_ff = AdaRMSNorm(dim, cond_dim)
        self.ff_up = GEGLU(dim, dim * mlp_mult)
        self.ff_down = zero_init(nn.Linear(dim * mlp_mult, dim, bias=False))

    def forward(self, x, cond, theta):
        h = self.norm_attn(x, cond)
        x = x + self.attn(h, h, theta=theta)
        return x + self.ff_down(self.ff_up(self.norm_ff(x, cond)))


class CrossBlock(nn.Module):
    FAR = 100.0

    def __init__(self, dim, num_heads, mlp_mult, cond_dim):
        super().__init__()
        self.norm_q = AdaRMSNorm(dim, cond_dim)
        self.norm_kv = RMSNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm_ff = AdaRMSNorm(dim, cond_dim)
        self.ff_up = GEGLU(dim, dim * mlp_mult)
        self.ff_down = zero_init(nn.Linear(dim * mlp_mult, dim, bias=False))

    def forward(self, x, cond, context, window):
        x = x + self.attn(self.norm_q(x, cond), self.norm_kv(context), attn_mask=window[:, None].to(context.dtype))
        return x + self.ff_down(self.ff_up(self.norm_ff(x, cond)))


class FourierEmbedding(nn.Module):
    def __init__(self, in_dim, out_dim, std=16.0):
        super().__init__()
        self.register_buffer("freqs", torch.randn(in_dim, out_dim // 2) * std)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            proj = 2 * math.pi * (x.float() @ self.freqs)
            return torch.cat((proj.sin(), proj.cos()), dim=-1)
