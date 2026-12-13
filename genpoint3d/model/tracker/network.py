import math

import torch
from torch import nn

from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.model.tracker.layers import Block, CrossBlock, FourierEmbedding, RMSNorm, RoPE, zero_init

IDENTITY_6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def rotation(six):
    a = nn.functional.normalize(six[..., :3], dim=-1)
    b = nn.functional.normalize(six[..., 3:] - (a * six[..., 3:]).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


def carried(R, c, anchor, query_t):
    B, T, S = R.shape[:3]
    N = anchor.shape[1]
    Rq = R.gather(1, query_t[:, :, None, None, None].expand(B, N, S, 3, 3))
    cq = c.gather(1, query_t[:, :, None, None].expand(B, N, S, 3))
    local = torch.einsum("bnsji,bnsj->bnsi", Rq, anchor[:, :, None] - cq)
    world = torch.einsum("btsij,bnsj->btnsi", R, local) + c[:, :, None]
    return (world - anchor[:, None, :, None]) / TRAJ_SCALE_DISP


def membership(mask, query_t, grid):
    B, T, P, K = mask.shape
    N, g = query_t.shape[1], math.isqrt(P)
    at = mask.gather(1, query_t[:, :, None, None].expand(B, N, P, K)).permute(0, 1, 3, 2).reshape(B * N, K, g, g)
    return nn.functional.grid_sample(at, grid.reshape(B * N, 1, 1, 2), padding_mode="border", align_corners=False).view(B, N, K)


class Slots(nn.Module):
    def __init__(self, slots=24, dim=256, depth=6, num_heads=4, mlp_mult=3, feat_dim=384):
        super().__init__()
        self.dim = dim
        self.queries = nn.Parameter(torch.randn(slots, dim) * 0.02)
        self.frame_proj = nn.Linear(feat_dim, dim, bias=False)
        self.patch_pos = FourierEmbedding(3, dim)
        self.temporal_blocks = nn.ModuleList(Block(dim, num_heads, mlp_mult) for _ in range(depth))
        self.spatial_blocks = nn.ModuleList(Block(dim, num_heads, mlp_mult) for _ in range(depth))
        self.cross_blocks = nn.ModuleList(CrossBlock(dim, num_heads, mlp_mult) for _ in range(depth))
        self.time_rope = RoPE(dim // num_heads, num_heads, n_axes=1)
        self.out_norm = RMSNorm(dim)
        self.turn = zero_init(nn.Linear(dim, 6))
        self.register_buffer("turn_start", torch.tensor(IDENTITY_6D))
        self.move = zero_init(nn.Linear(dim, 3))
        self.objectness = nn.Linear(dim, 1)
        self.slot_key = nn.Linear(dim, dim)
        self.patch_key = nn.Linear(dim, dim)
        self.none = nn.Parameter(torch.zeros(()))

    def window(self, h, frames, start):
        B, T, S, _ = h.shape
        frames = frames.reshape(B * T, -1, self.dim)
        theta = self.time_rope(torch.arange(start, start + T, device=h.device, dtype=h.dtype)[None, :, None].expand(B * S, T, 1) / 16)
        for temporal, spatial, cross in zip(self.temporal_blocks, self.spatial_blocks, self.cross_blocks):
            h = temporal(h.permute(0, 2, 1, 3).reshape(B * S, T, -1), theta)
            h = spatial(h.view(B, S, T, -1).permute(0, 2, 1, 3).reshape(B * T, S, -1), None)
            h = cross(h, frames).view(B, T, S, -1)
        return h

    def forward(self, context, patch_xyz, spans):
        B, T = context.shape[:2]
        frames = self.frame_proj(context) + self.patch_pos(patch_xyz).to(context.dtype)
        h = torch.empty(B, T, self.queries.shape[0], self.dim, device=context.device)
        carry = self.queries[None].expand(B, -1, -1)
        for start, end in spans:
            out = self.window(carry[:, None].expand(-1, end - start, -1, -1), frames[:, start:end], start)
            h = torch.cat([h[:, :start], out.to(h.dtype), h[:, end:]], 1)
            carry = out[:, -1]
        h = self.out_norm(h)
        with torch.autocast(device_type=h.device.type, enabled=False):
            R = rotation(self.turn(h).float() + self.turn_start)
            c = self.move(h).float() * TRAJ_SCALE_DISP
            mask = torch.einsum("btpd,btsd->btps", self.patch_key(frames.float()), self.slot_key(h.float())) / self.dim ** 0.5
            mask = torch.cat([mask, self.none.expand(*mask.shape[:3], 1)], -1)
            return R, c, mask, self.objectness(h.mean(1)).float()[..., 0]
