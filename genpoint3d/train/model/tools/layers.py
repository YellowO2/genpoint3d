import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


def zero_init(layer: nn.Linear, almost: bool = True) -> nn.Linear:
    if almost:
        nn.init.normal_(layer.weight, std=1e-4)
    else:
        nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def rms_norm(x: torch.Tensor, scale: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean_sq = x.pow(2).mean(dim=-1, keepdim=True, dtype=torch.float32)
    inv = torch.rsqrt(mean_sq + eps).to(x.dtype)
    return x * inv * scale.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.scale, self.eps)


class AdaRMSNorm(nn.Module):
    def __init__(self, dim: int, cond_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.linear = zero_init(nn.Linear(cond_dim, dim, bias=False))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.linear(cond) + 1.0, self.eps)


class GEGLU(nn.Linear):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__(in_dim, out_dim * 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = super().forward(x).chunk(2, dim=-1)
        return value * F.gelu(gate)


def apply_rope(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    d = theta.shape[-1]
    x1, x2, rest = x[..., :d], x[..., d : 2 * d], x[..., 2 * d :]
    cos, sin = torch.cos(theta), torch.sin(theta)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest), dim=-1)


class RoPE(nn.Module):
    def __init__(self, head_dim: int, num_heads: int, n_axes: int = 1, max_freq: float = 10.0) -> None:
        super().__init__()
        per_axis = (head_dim // 2) // n_axes
        if per_axis == 0:
            raise ValueError(f"head_dim {head_dim} too small for {n_axes} rotary axes")
        self.n_axes, self.per_axis = n_axes, per_axis

        n = num_heads * per_axis
        freqs = torch.linspace(math.log(math.pi), math.log(max_freq * math.pi), n + 1)[:-1].exp()
        self.register_buffer("freqs", freqs.view(per_axis, num_heads).T.contiguous()[None].repeat(n_axes, 1, 1))

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=pos.device.type, enabled=False):
            theta = pos.float()[..., None, None] * self.freqs
        theta = theta.movedim(-2, -3)
        theta = theta.flatten(-2)
        return theta.transpose(-3, -2)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, context_dim: Optional[int] = None) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.scale = nn.Parameter(torch.full([num_heads], 10.0))
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(context_dim if context_dim else dim, dim * 2, bias=False)
        self.to_out = zero_init(nn.Linear(dim, dim, bias=False))

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        theta: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self._split(self.to_q(x))
        k, v = (self._split(t) for t in self.to_kv(context if context is not None else x).chunk(2, dim=-1))

        s = self.scale[None, :, None, None]
        q = F.normalize(q, dim=-1) * s.sqrt()
        k = F.normalize(k, dim=-1) * s.sqrt()

        if theta is not None:
            q, k = apply_rope(q, theta), apply_rope(k, theta)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=1.0)
        return self.to_out(out.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_mult: int, cond_dim: int) -> None:
        super().__init__()
        self.norm_attn = AdaRMSNorm(dim, cond_dim)
        self.attn = Attention(dim, num_heads)
        self.norm_ff = AdaRMSNorm(dim, cond_dim)
        self.ff_up = GEGLU(dim, dim * mlp_mult)
        self.ff_down = zero_init(nn.Linear(dim * mlp_mult, dim, bias=False))

    def forward(self, x, cond, theta=None, attn_mask=None):
        x = x + self.attn(self.norm_attn(x, cond), theta=theta, attn_mask=attn_mask)
        x = x + self.ff_down(self.ff_up(self.norm_ff(x, cond)))
        return x


class CrossBlock(nn.Module):
    FAR = 100.0

    def __init__(self, dim: int, num_heads: int, mlp_mult: int, cond_dim: int) -> None:
        super().__init__()
        self.norm_q = AdaRMSNorm(dim, cond_dim)
        self.norm_kv = RMSNorm(dim)
        self.attn = Attention(dim, num_heads, context_dim=dim)
        self.norm_ff = AdaRMSNorm(dim, cond_dim)
        self.ff_up = GEGLU(dim, dim * mlp_mult)
        self.ff_down = zero_init(nn.Linear(dim * mlp_mult, dim, bias=False))

    def forward(self, x, cond, context, window):
        x = x + self.attn(self.norm_q(x, cond), context=self.norm_kv(context),
                          attn_mask=window[:, None].to(context.dtype))
        x = x + self.ff_down(self.ff_up(self.norm_ff(x, cond)))
        return x


class FourierEmbedding(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, std: float = 16.0) -> None:
        super().__init__()
        if out_dim % 2:
            raise ValueError("out_dim must be even")
        self.register_buffer("freqs", torch.randn(in_dim, out_dim // 2) * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            proj = 2 * math.pi * (x.float() @ self.freqs)
            return torch.cat((proj.sin(), proj.cos()), dim=-1)
