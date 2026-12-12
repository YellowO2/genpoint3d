import torch
from torch import nn

from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.model.tracker.fine import FineFinder
from genpoint3d.model.tracker.layers import Block, CrossBlock, FourierEmbedding, RMSNorm, RoPE, posenc, zero_init


def project(pos, proj):
    q = torch.einsum("btij,btnj->btni", proj[..., :3], pos) + proj[:, :, None, :, 3]
    z = q[..., 2]
    return (q[..., :2] / z.clamp_min(1e-4)[..., None]).clamp(-1.0, 2.0), z


def along_ray_at_query(step, anchor, query_t, proj, start):
    P = proj.float().gather(1, query_t[..., None, None].expand(-1, -1, 3, 4))
    centre = -torch.linalg.solve(P[..., :3], P[..., 3:])[..., 0]
    ray = nn.functional.normalize(anchor.float() - centre, dim=-1)[:, None]
    along = (step * ray).sum(-1, keepdim=True) * ray.to(step.dtype)
    at_query = start + torch.arange(step.shape[1], device=step.device)[None, :, None] == query_t[:, None]
    return torch.where(at_query[..., None], along, step)


class Tracker(nn.Module):
    def __init__(self, dim=256, depth=6, num_heads=4, mlp_mult=3, feat_dim=384, cross_window=49, fine_neigh=32):
        super().__init__()
        self.dim, self.cross_window = dim, cross_window
        head_dim = dim // num_heads
        self.token_proj = nn.Linear(3, dim, bias=False)
        self.motion_proj = zero_init(nn.Linear(6 * 33 + 2 * 33, dim, bias=False), almost=False)
        self.frame_proj = nn.Linear(feat_dim, dim, bias=False)
        self.patch_pos = FourierEmbedding(3, dim)
        self.id_feature_proj = nn.Linear(feat_dim, dim, bias=False)
        self.anchor_emb = FourierEmbedding(3, dim)
        self.cond_mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.temporal_blocks = nn.ModuleList(Block(dim, num_heads, mlp_mult, dim) for _ in range(depth))
        self.spatial_blocks = nn.ModuleList(Block(dim, num_heads, mlp_mult, dim) for _ in range(depth))
        self.cross_blocks = nn.ModuleList(CrossBlock(dim, num_heads, mlp_mult, dim) for _ in range(depth))
        self.time_rope = RoPE(head_dim, num_heads, n_axes=1)
        self.space_rope = RoPE(head_dim, num_heads, n_axes=3)
        self.out_norm = RMSNorm(dim)
        self.place = zero_init(nn.Linear(dim, 3, bias=False))
        self.fine = FineFinder(neigh=fine_neigh)
        self.fine_cond = zero_init(nn.Linear(self.fine.out_dim, dim), almost=False)
        self.fine_tok = zero_init(nn.Linear(self.fine.out_dim, dim, bias=False), almost=False)
        self.query_in = nn.Parameter(torch.zeros(2, dim))

    def positions(self, x, anchor):
        return x * TRAJ_SCALE_DISP + anchor[:, None]

    def forward(self, x, anchor, query_t, id_card, context, patch_xyz, fine_map, proj, fine_xyz, start, end):
        lo = max(start - 1, 0)
        with torch.autocast(device_type=x.device.type, enabled=False):
            seen = self.positions(x[:, lo:end].float(), anchor.float())
            seen_uv, _ = project(seen, proj[:, lo:end].float())
            uv0 = project(anchor.float()[:, :, None], proj.float().gather(1, query_t[..., None, None].expand(-1, -1, 3, 4)))[0][:, :, 0]
            step = seen.diff(dim=1)
            zero = torch.zeros_like(seen[:, :1])
            motion = torch.cat([posenc(torch.cat([torch.cat([-step, zero], 1), torch.cat([zero, step], 1)], -1)), posenc(seen_uv)], -1)
            pos, motion = seen[:, start - lo:], motion[:, start - lo:]
            context, patch_xyz = context[:, start:end], patch_xyz[:, start:end]
            near = torch.cdist(pos, patch_xyz.float()).topk(self.cross_window, dim=-1, largest=False).indices
        B, T, N, _ = pos.shape
        window = torch.full((B, T, N, patch_xyz.shape[2]), -CrossBlock.FAR, device=x.device).scatter(-1, near, 0.0)
        fine = self.fine(fine_map[:, lo:end], fine_xyz[:, lo:end], seen_uv, uv0, seen, anchor, query_t, fine_map, fine_xyz)[:, start - lo:]

        cond = self.anchor_emb(anchor)[:, None] + self.id_feature_proj(id_card)[:, None]
        cond = self.cond_mlp(cond + self.fine_cond(fine).to(cond.dtype))
        context = self.frame_proj(context) + self.patch_pos(patch_xyz).to(context.dtype)

        t = torch.arange(start, end, device=x.device)[None, :, None]
        q = query_t[:, None]
        h = self.token_proj(x[:, start:end]) + self.motion_proj(motion) + self.fine_tok(fine)
        h = h + ((t < q)[..., None] * self.query_in[0] + (t == q)[..., None] * self.query_in[1]).to(h.dtype)

        theta_time = self.time_rope(torch.linspace(-1, 1, T, device=x.device)[None, :, None].expand(B * N, T, 1))
        theta_space = self.space_rope(pos.reshape(B * T, N, 3))
        cs = cond.reshape(B * T, N, -1)
        ct = cond.permute(0, 2, 1, 3).reshape(B * N, T, -1)
        for temporal, spatial, cross in zip(self.temporal_blocks, self.spatial_blocks, self.cross_blocks):
            h = temporal(h.permute(0, 2, 1, 3).reshape(B * N, T, -1), ct, theta_time)
            h = h.view(B, N, T, -1).permute(0, 2, 1, 3).reshape(B * T, N, -1)
            h = spatial(h, cs, theta_space)
            h = cross(h, cs, context.reshape(B * T, -1, self.dim), window.reshape(B * T, N, -1)).view(B, T, N, -1)
        return along_ray_at_query(self.place(self.out_norm(h)), anchor, query_t, proj, start)
