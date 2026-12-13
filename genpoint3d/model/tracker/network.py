import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.ops import roi_align

from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.model.tracker.layers import Block, CrossBlock, FourierEmbedding, RMSNorm, zero_init
from genpoint3d.week14.train.model.BasicEncoder import BasicEncoder

IDENTITY_6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
GRID = 8
MARGIN = 1.5
NEAR_M = 0.05
OUTSIDE = -20.0


def exact(x):
    return torch.autocast(x.device.type, enabled=False)


def rotation(six):
    six = six.float()
    a = nn.functional.normalize(six[..., :3], dim=-1)
    b = nn.functional.normalize(six[..., 3:] - (a * six[..., 3:]).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


def six_of(R):
    return torch.cat([R[..., :, 0], R[..., :, 1]], -1)


def carried(R, c, anchor, query_t):
    with exact(R):
        return carried_exact(R.float(), c.float(), anchor.float(), query_t)


def carried_exact(R, c, anchor, query_t):
    B, T, S = R.shape[:3]
    N = anchor.shape[1]
    Rq = R.gather(1, query_t[:, :, None, None, None].expand(B, N, S, 3, 3))
    cq = c.gather(1, query_t[:, :, None, None].expand(B, N, S, 3))
    local = torch.einsum("bnsji,bnsj->bnsi", Rq, anchor[:, :, None] - cq)
    world = torch.einsum("btsij,bnsj->btnsi", R, local) + c[:, :, None]
    return (world - anchor[:, None, :, None]) / TRAJ_SCALE_DISP


def membership(boxes, masks, none, query_t, uv):
    N, S = query_t.shape[1], boxes.shape[2]
    box, mask = boxes[0, query_t[0]], masks[0, query_t[0]]
    lo, hi = box[..., :2], box[..., 2:]
    inside = ((uv[0, :, None] >= lo) & (uv[0, :, None] <= hi)).all(-1)
    at = ((uv[0, :, None] - lo) / (hi - lo) * 2 - 1).reshape(N * S, 1, 1, 2)
    logit = nn.functional.grid_sample(mask.reshape(N * S, 1, GRID, GRID), at, align_corners=False).view(N, S)
    logit = torch.where(inside, logit, torch.full_like(logit, OUTSIDE))
    return torch.cat([logit, none.expand(N, 1)], -1)[None]


def windows(c, r, unit, proj, focal):
    with exact(c):
        return windows_exact(c.float(), r, unit, proj, focal)


def windows_exact(c, r, unit, proj, focal):
    x = torch.einsum("ij,sj->si", proj[:, :3], c) + proj[:, 3]
    z = x[:, 2].clamp_min(NEAR_M)
    half = focal[None] * (MARGIN * r * unit / z)[:, None]
    return torch.cat([x[:, :2] / z[:, None] - half, x[:, :2] / z[:, None] + half], -1)


class Tracker(nn.Module):
    def __init__(self, dim=256, wide_depth=2, narrow_depth=3, num_heads=4, mlp_mult=3, dino_dim=384, cnn_dim=128):
        super().__init__()
        self.dim = dim
        self.cnn = BasicEncoder(cnn_dim).requires_grad_(False)
        self.start = nn.Parameter(torch.randn(dim) * 0.02)
        self.feedback = nn.Linear(9, dim)
        self.predict_move, self.predict_turn = zero_init(nn.Linear(dim, 3)), zero_init(nn.Linear(dim, 6))
        self.patch_proj = nn.Linear(dino_dim, dim, bias=False)
        self.patch_pos = FourierEmbedding(3, dim)
        self.slot_blocks = nn.ModuleList(Block(dim, num_heads, mlp_mult) for _ in range(wide_depth))
        self.wide_blocks = nn.ModuleList(CrossBlock(dim, num_heads, mlp_mult) for _ in range(wide_depth))
        self.coarse = zero_init(nn.Linear(dim, 3))
        self.cell_proj = nn.Linear(cnn_dim + dino_dim + 1, dim, bias=False)
        self.cell_pos = FourierEmbedding(3, dim, std=1.0)
        self.memory_kind = nn.Parameter(torch.randn(3, dim) * 0.02)
        self.match_blocks = nn.ModuleList(CrossBlock(dim, num_heads, mlp_mult) for _ in range(narrow_depth))
        self.read_blocks = nn.ModuleList(CrossBlock(dim, num_heads, mlp_mult) for _ in range(narrow_depth))
        self.out_norm = RMSNorm(dim)
        self.move, self.turn = zero_init(nn.Linear(dim, 3)), zero_init(nn.Linear(dim, 6))
        self.slot_key, self.cell_key = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.none = nn.Parameter(torch.zeros(()))
        self.register_buffer("identity_6d", torch.tensor(IDENTITY_6D))

    def load_cnn(self, path):
        self.cnn.load_state_dict({k[len("fnet."):]: v for k, v in torch.load(path, map_location="cpu").items() if k.startswith("fnet.")})

    @torch.no_grad()
    def cnn_maps(self, frames):
        return torch.stack([self.cnn(f[None].permute(0, 3, 1, 2).float() / 127.5 - 1.0)[0] for f in frames])

    def cells(self, maps, box):
        rois = torch.cat([torch.zeros_like(box[:, :1]), box], -1)
        return [roi_align(m[None].float(), rois * rois.new_tensor([1, m.shape[-1], m.shape[-2], m.shape[-1], m.shape[-2]]), GRID,
                          aligned=True).flatten(2).transpose(1, 2) for m in maps]

    def cell_tokens(self, cnn, dino, inside, xyz, c, R, r):
        with exact(c):
            local = torch.einsum("sji,snj->sni", R.float(), xyz.float() - c.float()[:, None]) / r[:, None, None]
        return self.cell_proj(torch.cat([cnn, dino, inside], -1)) + self.cell_pos(local)

    def step(self, t, h, c, R, v, dR, memory, start, maps, context, patch_xyz, proj, focal, unit, r):
        if t:
            h = h + self.feedback(torch.cat([v / r[:, None], six_of(dR)], -1))
            c_pred = c + v + r[:, None] * self.predict_move(self.out_norm(h)).float()
            turn = rotation(self.predict_turn(self.out_norm(h)) + self.identity_6d)
            with exact(c):
                R_pred = rotation(six_of(turn @ dR @ R))
        else:
            c_pred, R_pred = c, R
        patches = self.patch_proj(context)[None] + self.patch_pos(patch_xyz)[None]
        place = self.patch_pos(c_pred)[None]
        for slot_block, wide_block in zip(self.slot_blocks, self.wide_blocks):
            h = wide_block(slot_block(h[None], None), patches, place)[0]
        c_coarse = c_pred + r[:, None] * self.coarse(self.out_norm(h)).float()
        box = windows(c_coarse.detach(), r, unit, proj, focal)
        f_cnn, f_dino, f_in, f_xyz = self.cells(maps, box)
        now = self.cell_tokens(f_cnn, f_dino, f_in, f_xyz, c_coarse.detach(), R_pred.detach(), r)
        seen = now + self.memory_kind[2] if t == 0 else torch.cat([start + self.memory_kind[0], memory + self.memory_kind[1]], 1)
        for match_block, read_block in zip(self.match_blocks, self.read_blocks):
            now = match_block(now, seen)
            h = read_block(h[:, None], now)[:, 0]
        out = self.out_norm(h)
        c_new = c_coarse + r[:, None] * self.move(out).float()
        turn = rotation(self.turn(out) + self.identity_6d)
        with exact(c):
            R_new = rotation(six_of(turn @ R_pred))
            dR = rotation(six_of(R_new @ R.transpose(1, 2)))
        mask = torch.einsum("snd,sd->sn", self.cell_key(now), self.slot_key(out)) / self.dim ** 0.5
        held = self.cell_tokens(f_cnn, f_dino, f_in, f_xyz, c_new.detach(), R_new.detach(), r)
        return h, c_new, R_new, c_new - c, dR, held, c_pred, c_coarse, box, mask

    def forward(self, context, patch_xyz, frames, xyz_map, proj, focal, unit, c0, r):
        context, patch_xyz, frames, xyz_map, proj, focal, c0, r = (x[0] for x in (context, patch_xyz, frames, xyz_map, proj, focal, c0, r))
        T, S, g = context.shape[0], c0.shape[0], int(context.shape[1] ** 0.5)
        cnn = self.cnn_maps(frames)
        dino = context.transpose(1, 2).reshape(T, -1, g, g)
        ones = torch.ones_like(xyz_map[:, :1])
        h = self.start.expand(S, -1)
        c, R = c0, torch.eye(3, device=c0.device).expand(S, 3, 3)
        v, dR = torch.zeros_like(c0), R
        memory = start = torch.zeros(S, GRID * GRID, self.dim, device=c0.device)
        keep = {k: [] for k in ("c", "R", "c_pred", "c_coarse", "box", "mask")}
        for t in range(T):
            maps = [cnn[t], dino[t], ones[t], xyz_map[t]]
            h, c, R, v, dR, memory, c_pred, c_coarse, box, mask = checkpoint(
                self.step, t, h, c, R, v, dR, memory, start, maps, context[t], patch_xyz[t], proj[t], focal[t], unit, r, use_reentrant=False)
            if t == 0:
                start = memory
            for k, x in zip(keep, (c, R, c_pred, c_coarse, box, mask.view(S, GRID, GRID))):
                keep[k].append(x)
        return {k: torch.stack(x)[None] for k, x in keep.items()} | {"none": self.none}
