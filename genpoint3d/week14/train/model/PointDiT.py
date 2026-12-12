import torch
import torch.nn.functional as F
from torch import nn

from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.week14.train.model.FineFinder import FineFinder, _posenc
from genpoint3d.week14.train.model.tools.layers import (
    Block, CrossBlock, FourierEmbedding, RMSNorm, RoPE, zero_init,
)
from genpoint3d.week14.train.tools.batch import whole_frames
from genpoint3d.week14.train.tools.camera import project
from genpoint3d.week14.train.tools.likeness import likeness


class PointDiT(nn.Module):
    def __init__(
        self,
        dim: int = 256,
        depth: int = 6,
        num_heads: int = 4,
        mlp_mult: int = 3,
        feat_dim: int = 384,
        traj_scale: float = TRAJ_SCALE_DISP,
        cross_window: int = 49,
        fine_neigh: int = 32,
        group_feedback: int = 0,
        feedback_scale: float = 1.0,
        fit_robust: int = 0,
        fit_fresh: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim, self.depth = dim, depth
        self.traj_scale = traj_scale
        self.cross_window = cross_window
        head_dim = dim // num_heads

        self.token_proj = nn.Linear(3, dim, bias=False)
        self.motion_proj = zero_init(nn.Linear(6 * 33 + 2 * 33, dim, bias=False), almost=False)
        self.frame_proj = nn.Linear(feat_dim, dim, bias=False)
        self.patch_pos = FourierEmbedding(3, dim)
        self.id_feature_proj = nn.Linear(feat_dim, dim, bias=False)

        self.anchor_emb = FourierEmbedding(3, dim)
        self.time_emb = FourierEmbedding(1, dim)
        self.cond_mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

        self.temporal_blocks = nn.ModuleList(Block(dim, num_heads, mlp_mult, dim) for _ in range(depth))
        self.spatial_blocks = nn.ModuleList(Block(dim, num_heads, mlp_mult, dim) for _ in range(depth))
        self.time_rope = RoPE(head_dim, num_heads, n_axes=1)
        self.space_rope = RoPE(head_dim, num_heads, n_axes=3)
        self.cross_blocks = nn.ModuleList(CrossBlock(dim, num_heads, mlp_mult, dim) for _ in range(depth))
        self.null_ctx = nn.Parameter(torch.randn(dim) * 0.02)

        self.out_norm = RMSNorm(dim)
        self.place = zero_init(nn.Linear(dim, 3, bias=False))

        self.fine = FineFinder(neigh=fine_neigh)
        self.fine_cond = zero_init(nn.Linear(self.fine.out_dim, dim), almost=False)
        self.gravity_in = zero_init(nn.Linear(1, dim, bias=False), almost=False)
        self.down_in = zero_init(nn.Linear(3, dim, bias=False), almost=False)
        self.down_unknown = nn.Parameter(torch.zeros(dim))
        self.down_out = nn.Linear(dim, 3)
        self.fine_tok = zero_init(nn.Linear(self.fine.out_dim, dim, bias=False), almost=False)

        self.vis_weight = nn.Parameter(torch.zeros(dim))
        self.vis_bias = nn.Parameter(torch.zeros(()))
        self.vis_in = nn.Parameter(torch.zeros(dim))
        self.query_in = nn.Parameter(torch.zeros(2, dim))
        self.group_feedback = group_feedback
        self.feedback_scale = feedback_scale
        self.group_out = nn.Linear(dim, group_feedback)
        self.group_in = zero_init(nn.Linear(group_feedback, dim, bias=False), almost=False)
        self.group_bias = nn.Parameter(torch.zeros(depth, num_heads))
        self.fit_robust, self.fit_fresh = fit_robust, fit_fresh
        self.rigid_in = zero_init(nn.Linear(99 + 1, dim, bias=False), almost=False)
        self.follow = zero_init(nn.Linear(dim, 1, bias=False), almost=False)
        self.centre_out = zero_init(nn.Linear(dim, 3, bias=False))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def lookup_pos(self, x: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return x * self.traj_scale + anchor[:, None]

    def forward(
        self,
        x: torch.Tensor,
        k: torch.Tensor,
        anchor: torch.Tensor,
        context: torch.Tensor,
        id_card: torch.Tensor,
        patch_xyz: torch.Tensor,
        fine_map: torch.Tensor,
        fine_proj: torch.Tensor,
        fine_xyz: torch.Tensor,
        query_t: torch.Tensor,
        gravity: torch.Tensor,
        down: torch.Tensor,
        down_known: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
        alive: torch.Tensor | None = None,
        vis_prev: torch.Tensor | None = None,
        group_prev: torch.Tensor | None = None,
        group_known: torch.Tensor | None = None,
        frames: tuple[int, int] | None = None,
        x_before: torch.Tensor | None = None,
        rigid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        B, T, N, _ = x.shape
        dev, dt = x.device, x.dtype
        start = 0 if frames is None else frames[0]
        if visual_mask is None:
            visual_mask = torch.ones(B, fine_map.shape[1], 2, 2, dtype=torch.bool, device=dev)
        clip_map, clip_proj, clip_xyz, clip_mask = fine_map, fine_proj, fine_xyz, visual_mask
        if frames is not None:
            cut = slice(*frames)
            context, visual_mask, patch_xyz, fine_map, fine_proj, fine_xyz = (
                None if t is None else t[:, cut]
                for t in (context, visual_mask, patch_xyz, fine_map, fine_proj, fine_xyz))
        whole, some = whole_frames(visual_mask), visual_mask.flatten(2).any(-1)

        with torch.autocast(device_type=dev.type, enabled=False):
            pos = self.lookup_pos(x.float(), anchor.float())
            patch_xyz = patch_xyz.float()
            dist2 = (pos.pow(2).sum(-1)[..., None]
                     + patch_xyz.pow(2).sum(-1)[:, :, None]
                     - 2 * torch.einsum("btnc,btpc->btnp", pos, patch_xyz)).clamp_min(0)
            uv, _ = project(pos, fine_proj.float())

        d = dist2.reshape(B * T, N, -1)
        near = d.topk(self.cross_window, dim=-1, largest=False).indices
        window = torch.full_like(d, -CrossBlock.FAR).scatter(-1, near, 0.0)
        window = window * whole.reshape(B * T, 1, 1)

        if start > 0:
            b_map, b_proj, b_xyz, b_view = (t[:, start - 1:start] for t in (clip_map, clip_proj, clip_xyz, clip_mask))
            with torch.autocast(device_type=dev.type, enabled=False):
                pos_b = self.lookup_pos(x_before.float(), anchor.float())
        else:
            b_map, b_proj, b_xyz, pos_b = fine_map[:, :1], fine_proj[:, :1], fine_xyz[:, :1], pos[:, :1]
            b_view = torch.zeros_like(visual_mask[:, :1])
        with torch.autocast(device_type=dev.type, enabled=False):
            uv_b, _ = project(pos_b, b_proj.float())
        fine = self._fine_at_queries(torch.cat([b_map, fine_map], 1), torch.cat([b_xyz, fine_xyz], 1),
                                     clip_map, clip_proj, clip_xyz, torch.cat([uv_b, uv], 1),
                                     torch.cat([pos_b, pos], 1), anchor, query_t,
                                     torch.cat([b_view, visual_mask], 1), clip_mask)
        half = self.fine.out_dim // 2
        prev_ok = torch.cat([b_view.flatten(2).any(-1), some[:, :-1]], 1) & some
        fine = torch.cat([fine[..., :half] * some[..., None, None], fine[..., half:] * prev_ok[..., None, None]], -1)

        cond = self.time_emb(k[:, None, None].expand(B, T, 1))[:, :, None] + self.anchor_emb(anchor)[:, None]
        cond = cond + self.id_feature_proj(id_card)[:, None]
        cond = cond + self.fine_cond(fine).to(cond.dtype)
        told = self.gravity_in(gravity[:, None].to(cond.dtype)) + torch.where(
            down_known[:, None], self.down_in(down.to(cond.dtype)), self.down_unknown.to(cond.dtype))
        cond = cond + told[:, None, None]
        cond = self.cond_mlp(cond)

        context = self.frame_proj(context)
        context = context + self.patch_pos(patch_xyz).to(context.dtype)
        context = torch.where(whole[..., None, None], context, self.null_ctx.to(context.dtype))

        h = self.token_proj(x)
        with torch.autocast(device_type=dev.type, enabled=False):
            step = pos.diff(dim=1)
            fwd = torch.cat([-step, torch.zeros_like(pos[:, :1])], dim=1)
            bwd = torch.cat([torch.zeros_like(pos[:, :1]), step], dim=1)
            seen = _posenc(uv) * some[..., None, None]
            motion = torch.cat([_posenc(torch.cat([fwd, bwd], -1)), seen], -1)
        h = h + self.motion_proj(motion.to(h.dtype))
        h = h + self.fine_tok(fine).to(h.dtype)
        if rigid is not None:
            with torch.autocast(device_type=dev.type, enabled=False):
                r = torch.cat([_posenc(rigid[..., :3].float().clamp(-2, 2)),
                               rigid[..., 3:4].float()], -1)
            h = h + self.rigid_in(r.to(h.dtype))
        belief = torch.sigmoid(vis_prev.float()) - 0.5
        h = h + (self.feedback_scale * belief[..., None].to(h.dtype)) * self.vis_in.to(h.dtype)
        t = torch.arange(start, start + T, device=dev)[None, :, None]
        q = query_t[:, None]
        h = h + ((t < q)[..., None] * self.query_in[0] + (t == q)[..., None] * self.query_in[1]).to(h.dtype)

        v = (group_prev.float() if group_prev is not None
             else torch.zeros(B, N, self.group_feedback, device=dev))
        h = h + self.feedback_scale * self.group_in(v.to(h.dtype))[:, None]
        known = group_known if group_known is not None else torch.ones(B, N, dtype=torch.bool, device=dev)
        live = alive if alive is not None else torch.ones(B, N, dtype=torch.bool, device=dev)
        per_frame = lambda x: x[:, None].expand(B, T, *x.shape[1:]).reshape(B * T, *x.shape[1:])
        v_r, known_r, live_r = per_frame(v), per_frame(known), per_frame(live)
        biases = [_point_bias(v_r, known_r, live_r, self.feedback_scale * self.group_bias[d], h.dtype)
                  for d in range(self.depth)]

        t_pos = torch.linspace(-1, 1, T, device=dev, dtype=dt)[None, :, None].expand(B * N, T, 1)
        theta_time = self.time_rope(t_pos)
        theta_space = self.space_rope(pos.reshape(B * T, N, 3).to(dt))

        for d, (temporal, spatial, cross) in enumerate(zip(self.temporal_blocks, self.spatial_blocks,
                                                           self.cross_blocks)):
            ht = h.permute(0, 2, 1, 3).reshape(B * N, T, -1)
            ct = cond.permute(0, 2, 1, 3).reshape(B * N, T, -1)
            h = temporal(ht, ct, theta=theta_time)
            h = h.view(B, N, T, -1).permute(0, 2, 1, 3)

            hs = h.reshape(B * T, N, -1)
            cs = cond.reshape(B * T, N, -1)
            h = spatial(hs, cs, theta=theta_space, attn_mask=biases[d])

            h = cross(h, cs, context.reshape(B * T, -1, self.dim), window=window).view(B, T, N, -1)

        h = self.out_norm(h)
        logits = F.linear(h, self.vis_weight[None], self.vis_bias[None])[..., 0]
        groups = self.group_out(h).float().mean(1)
        here = (alive if alive is not None else torch.ones(B, N, dtype=torch.bool, device=dev)).float()
        pooled = (h.float().mean(1) * here[..., None]).sum(1) / here.sum(1, keepdim=True).clamp_min(1)
        down_said = F.normalize(self.down_out(pooled).float(), dim=-1)
        arrow = self.centre_out(h)
        step = self.place(h)
        if rigid is not None:
            step = step + self.follow(h) * (rigid[..., :3].float().clamp(-2, 2) / self.traj_scale).to(step.dtype)
        return step, logits, groups, down_said, arrow

    def _fine_at_queries(self, fine_map, fine_xyz, clip_map, clip_proj, clip_xyz, uv, pos, anchor,
                         query_t, view, clip_view):
        h, w = fine_map.shape[-2:]
        with torch.autocast(device_type=uv.device.type, enabled=False):
            proj_q = clip_proj.float().gather(1, query_t[..., None, None].expand(-1, -1, 3, 4))
            uv0 = project(anchor.float()[:, :, None], proj_q)[0][:, :, 0]
            places = dict(xyz=fine_xyz.float(), pos=pos, pos0=anchor.float(), xyz0=clip_xyz.float())
        return self.fine(fine_map, clip_map, uv, uv0, query_t=query_t, ok=_cells(view, h, w),
                         ok0=_cells(clip_view, h, w), **places)


def _point_bias(v, known, live, scale, dtype) -> torch.Tensor:
    gone = ((~live).to(dtype) * -1e4)[:, None, None, :]
    a = likeness(v[:, :, None], v[:, None]) * (known[:, :, None] & known[:, None, :])
    return (a[:, None] * scale[None, :, None, None]).to(dtype) + gone


def _cells(view: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return view.repeat_interleave(h // 2, 2).repeat_interleave(w // 2, 3)
