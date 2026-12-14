import math

import torch
import torch._inductor.config
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask
from torch.utils.checkpoint import checkpoint
from torchvision.ops import roi_align

from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.model.tracker.layers import Block, CrossBlock, FourierEmbedding, RMSNorm, RoPE, zero_init
from genpoint3d.week14.train.model.BasicEncoder import BasicEncoder

IDENTITY_6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
GRID = 16
MARGIN = 1.3
NEAR_M = 0.05
OUTSIDE = -20.0
BOX_LOW, BOX_HIGH = -1.0, 2.0
RECENT, MEMORY = 2, 6
LOOK_RADIUS, LOOK_LEVELS = 3, 4
CNN_PIXEL = 0.375
GAP_CLAMP = 2.0
PEAK_TEMPERATURE = 0.1
MATCHED = LOOK_LEVELS * ((2 * LOOK_RADIUS + 1) ** 2 + 3) + 4
FIT_DAMPING = 0.1
TRUST_START = -10.0
LOOKS = 4
MOVE_SCALE = 8.0
READER_WIDTH = 128
KEY_DEGREES, KEY_SEEN_RADII = 10.0, 1.5
POINT_REACH, POINT_SEEN, MATCH_TOP, MATCH_OFFSET, NOT_A_POINT = 0.15, 0.05, 4, 0.1, -1e4
torch._dynamo.config.recompile_limit = 64
torch._inductor.config.triton.coalesce_tiling_analysis = False


def exact(x):
    return torch.autocast(x.device.type, enabled=False)


def rotation_of(six):
    six = six.float()
    a = nn.functional.normalize(six[..., :3], dim=-1)
    b = nn.functional.normalize(six[..., 3:] - (a * six[..., 3:]).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)


def six_of(rotation):
    return torch.cat([rotation[..., :, 0], rotation[..., :, 1]], -1)


def carried(rotation, position, anchor, query_t):
    rotation, position, anchor = rotation.float(), position.float(), anchor.float()
    B, T, S = rotation.shape[:3]
    N = anchor.shape[1]
    with exact(rotation):
        rotation_at_query = rotation.gather(1, query_t[:, :, None, None, None].expand(B, N, S, 3, 3))
        position_at_query = position.gather(1, query_t[:, :, None, None].expand(B, N, S, 3))
        local = torch.einsum("bnsji,bnsj->bnsi", rotation_at_query, anchor[:, :, None] - position_at_query)
        world = torch.einsum("btsij,bnsj->btnsi", rotation, local) + position[:, :, None]
        return (world - anchor[:, None, :, None]) / TRAJ_SCALE_DISP


def membership(windows, masks, query_t, uv):
    N, S = query_t.shape[1], windows.shape[2]
    window, mask = windows[0, query_t[0]], masks[0, query_t[0]]
    lo, hi = window[..., :2], window[..., 2:]
    inside = ((uv[0, :, None] >= lo) & (uv[0, :, None] <= hi)).all(-1)
    at = ((uv[0, :, None] - lo) / (hi - lo).clamp_min(1e-6) * 2 - 1).reshape(N * S, 1, 1, 2)
    logit = nn.functional.grid_sample(mask.reshape(N * S, 1, GRID, GRID), at, align_corners=False).view(N, S)
    logit = torch.where(inside, logit, torch.full_like(logit, OUTSIDE))
    return torch.cat([logit, logit.new_zeros(N, 1)], -1)[None]


def box_around(position, radius, unit, camera, focal, change):
    with exact(position):
        on_image = torch.einsum("fij,fsj->fsi", camera[..., :3], position.float()) + camera[:, None, :, 3]
        depth = on_image[..., 2].clamp_min(NEAR_M)
        half = focal[:, None] * (radius * unit / depth)[..., None]
        change = change.float()
        centre = on_image[..., :2] / depth[..., None] + change[..., :2] * half
        half = half * change[..., 2:].exp()
        return torch.cat([centre - half, centre + half], -1).clamp(BOX_LOW, BOX_HIGH)


def on_image_at(camera, xyz):
    camera = (camera if camera.dim() == 4 else camera[:, None]).expand(-1, xyz.shape[1], -1, -1)
    seen = torch.einsum("fsij,fsnj->fsni", camera[..., :3].float(), xyz.float()) + camera[..., 3].float()[:, :, None]
    return seen[..., :2] / seen[..., 2:].clamp_min(NEAR_M)


def sampled(level, uv):
    F, S, N = uv.shape[:3]
    if level.dim() == 5:
        return sampled(level.expand(F, S, *level.shape[2:]).flatten(0, 1), uv.flatten(0, 1)[:, None]).unflatten(0, (F, S)).squeeze(3).transpose(1, 2)
    return nn.functional.grid_sample(level.float(), uv.reshape(F, -1, 1, 2) * 2 - 1, align_corners=False).view(F, -1, S, N, *uv.shape[3:-1])


def volume_of(fine, at_frame, feature):  # the correlation volume: each cell against every spot of its old frame, made once per round and reference and read at every look, in bf16 (RAFT)
    F, S, N = feature.shape[:3]
    top = torch.matmul(feature.to(fine.dtype), fine[at_frame].flatten(-2)).reshape(F * S * N, 1, *fine.shape[-2:])
    return [nn.functional.avg_pool2d(top, 2 ** l) if l else top for l in range(LOOK_LEVELS)]


def look_around(volume, uv):  # the where-step: each cell's look into its correlation volume, in a small grid around where the pose puts it
    step = torch.arange(-LOOK_RADIUS, LOOK_RADIUS + 1, device=uv.device, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(step, step, indexing="xy"), -1).reshape(-1, 2)
    width = uv.new_tensor(volume[0].shape[-1:-3:-1]).float()
    F, S, N = uv.shape[:3]
    corr = [nn.functional.grid_sample(level, ((uv[..., None, :].float() + grid * 2 ** l / width).reshape(F * S * N, -1, 1, 2) * 2 - 1).to(level.dtype), align_corners=False).view(F, S, N, -1).float() for l, level in enumerate(volume)]
    peaks = [torch.cat([torch.einsum("fsnk,kd->fsnd", torch.softmax(c / PEAK_TEMPERATURE, -1), grid * 2 ** l), c.amax(-1, keepdim=True)], -1) for l, c in enumerate(corr)]  # the soft peak at each level, in full-resolution pixels (LoFTR)
    return torch.cat(corr + peaks, -1)


def viewed(position, rotation, camera, xyz_map, radius):  # the keyframes: the object's rotation as the camera sees it, and whether its centre is in the image with nothing in front
    with exact(position):
        a = camera[..., :3].float()
        back = nn.functional.normalize(a[:, 2], dim=-1)
        down = nn.functional.normalize(a[:, 1] - (a[:, 1] * back).sum(-1, keepdim=True) * back, dim=-1)
        seen_as = torch.stack([torch.cross(down, back, dim=-1), down, back], 1)[:, None] @ rotation.float()
        uv = on_image_at(camera, position[:, :, None]) + CNN_PIXEL / xyz_map.new_tensor(xyz_map.shape[-1:-3:-1]).float()
        surface = sampled(xyz_map.float(), uv).permute(0, 2, 3, 1)[:, :, 0]
        seen = ((uv >= 0) & (uv <= 1)).all(-1)[:, :, 0] & ((surface - position.float()).norm(dim=-1) < KEY_SEEN_RADII * radius.float())
    return seen_as.flatten(-2), seen


def key_step(views, seen, kept):  # the keyframes (BundleTrack): the last frame is kept when it is seen and turned over KEY_DEGREES from every kept one; the next frame compares with the kept frame nearest the last view, the last frame aside, and remembers frame 0, the kept frames nearest that view, and the last frames, at least RECENT, MEMORY in all (SAM 3, BundleTrack)
    near = (views[:-1] * views[-1]).sum(-1).masked_fill(~kept, -10.0)
    kept = torch.cat([kept, ((near < 1 + 2 * math.cos(math.radians(KEY_DEGREES))).all(0) & (seen | (len(near) == 0)))[None]])
    top = torch.cat([near[:1].clamp(min=10.0), near[1:]]).topk(min(MEMORY - RECENT, len(near)), 0)
    keys = torch.cat([torch.zeros_like(kept[:-1]).scatter_(0, top.indices, top.values > -10.0), torch.zeros_like(kept[:1])])
    later = (~keys).flip(0).cumsum(0).flip(0)
    remembered = keys | (~keys & (later <= MEMORY - keys.sum(0)))
    return kept, near.argmax(0) if len(near) else torch.zeros(views.shape[1], dtype=torch.long, device=views.device), remembered


def keyframes(views, seen):
    T, S = len(views) + 1, views.shape[1]
    kept, keys = torch.zeros(0, S, dtype=torch.bool, device=views.device), [torch.zeros(S, dtype=torch.long, device=views.device)]
    remembers = torch.eye(T, dtype=torch.bool, device=views.device).repeat(S, 1, 1)
    for t in range(1, T):
        kept, key, remembered = key_step(views[:t], seen[t - 1], kept)
        keys.append(key)
        remembers[:, t, :t] = remembered.T
    return torch.stack(keys), remembers


def local_of(xyz, position, rotation, radius):
    return torch.einsum("fsji,fsnj->fsni", rotation.float(), xyz.float() - position.float()[:, :, None]) / radius[..., None, None]


def skew(v):
    zero = torch.zeros_like(v[..., 0])
    return torch.stack([zero, -v[..., 2], v[..., 1], v[..., 2], zero, -v[..., 0], -v[..., 1], v[..., 0], zero], -1).view(*v.shape, 3)


def fitted(found, xyz, weight, position, rotation, radius):  # the fit: one weighted Gauss-Newton step of the pose to each cell's found object point (RAFT-3D, DROID-SLAM)
    a = torch.einsum("fsij,fsnj->fsni", rotation, found)
    error = (xyz - position[:, :, None]) / radius[..., None, None] - a
    J = torch.cat([-skew(a), torch.eye(3, device=a.device).expand(*a.shape, 3)], -1)
    weighted = J.transpose(-1, -2) * weight[..., None, None]
    step = torch.linalg.solve((weighted @ J).sum(2) + FIT_DAMPING * torch.eye(6, device=a.device), (weighted @ error[..., None]).sum(2))[..., 0]
    return position + radius[..., None] * step[..., 3:], torch.linalg.matrix_exp(skew(step[..., :3])) @ rotation


def written(cnn, dino, xyz, weight, camera, xyz_map, position, rotation, radius, points):  # the object model's write: each cell's frozen features onto the shape points near it in the object frame, summed, from frames whose object is seen (Point3R, OnePose++, BundleSDF)
    with exact(xyz), torch.no_grad():
        weight = weight * viewed(position, rotation, camera, xyz_map, radius)[1][..., None]
        near = torch.exp(-torch.cdist(local_of(xyz, position, rotation, radius), points.float()).square() / (2 * POINT_REACH ** 2)) * weight[..., None]
        return torch.einsum("fsnm,fsnc->fsmc", near, torch.cat([cnn, dino], -1).float()), near.sum(2)


def before(x, clips):
    x = x.view(clips, -1, *x.shape[1:])
    return (x.cumsum(1) - x).flatten(0, 1)


def window_of(box):
    centre, half = (box[..., :2] + box[..., 2:]) / 2, MARGIN * (box[..., 2:] - box[..., :2]) / 2
    return torch.cat([centre - half, centre + half], -1)


def crop(image, window, size):
    F, S = window.shape[:2]
    frame = torch.arange(F, device=window.device).repeat_interleave(S)[:, None].to(window.dtype)
    boxes = torch.cat([frame, window.reshape(F * S, 4) * window.new_tensor([image.shape[-1], image.shape[-2]]).repeat(2)], -1)
    return roi_align(image.float(), boxes, size, aligned=True).view(F, S, image.shape[1], size * size).transpose(2, 3)


SAVES_MEMORY = [False]


def saved(block, *args, **kwargs):
    return checkpoint(block, *args, use_reentrant=False, **kwargs) if SAVES_MEMORY[0] and torch.is_grad_enabled() else block(*args, **kwargs)


def remembered_cells(remembers, cells, kept):  # each cell reads the shape and the cells of the frames its object remembers
    def allowed(b, h, q, kv):
        return (kv < kept) | remembers[b, q // cells, (kv - kept).clamp(min=0) // cells]
    return create_block_mask(allowed, remembers.shape[0], None, remembers.shape[1] * cells, kept + remembers.shape[2] * cells, device=remembers.device, _compile=True)


class MoveReader(nn.Module):  # the move reader: look, add a small correction, look again from there (RAFT, CoTracker3, DPVO)
    def __init__(self, dim):
        super().__init__()
        self.start = nn.Linear(dim, READER_WIDTH)
        self.update = nn.GRUCell(MATCHED + 2, READER_WIDTH)
        self.out = nn.Sequential(RMSNorm(READER_WIDTH), zero_init(nn.Linear(READER_WIDTH, 2), almost=False))

    def forward(self, cell, old, where, then, feature, radius, first_look):
        width = where.new_tensor(old[1].shape[-1:-3:-1]).float()
        state, offset, each, steps = torch.tanh(self.start(cell)), torch.zeros_like(where), first_look, []
        with exact(where):
            volume = volume_of(old[0], old[4], feature)
        for look in range(LOOKS):
            if look:
                each = Tracker.looked(old, where + offset.detach() / width, then, volume, radius)
            taken = torch.cat([each, offset.detach() / MOVE_SCALE], -1)
            state = self.update(taken.flatten(0, -2), state.flatten(0, -2).to(taken.dtype)).view(*where.shape[:-1], READER_WIDTH)
            offset = offset.detach() + self.out(state).float()
            steps.append(offset)
        return torch.stack(steps, 2), each


class Tracker(nn.Module):
    def __init__(self, rounds, trains_cnn=False, dim=256, wide_depth=2, narrow_depth=3, num_heads=4, mlp_mult=3, dino_dim=384, cnn_dim=128):
        super().__init__()
        self.dim, self.dino_dim = dim, dino_dim
        self.encoder = BasicEncoder(cnn_dim) if trains_cnn else None
        self.first_token = nn.Parameter(torch.randn(dim) * 0.02)
        self.feedback = nn.Linear(9, dim)
        self.predict_move, self.predict_turn = zero_init(nn.Linear(dim, 3)), zero_init(nn.Linear(dim, 6))
        self.patch_proj = nn.Linear(dino_dim, dim, bias=False)
        self.place_code = FourierEmbedding(3, dim)
        self.object_blocks = nn.ModuleList(Block(dim, num_heads, mlp_mult) for _ in range(wide_depth))
        self.wide_blocks = nn.ModuleList(CrossBlock(dim, num_heads, mlp_mult) for _ in range(wide_depth))
        self.coarse_move = zero_init(nn.Linear(dim, 3))
        self.box_change = zero_init(nn.Linear(dim, 4), almost=False)
        self.cell_proj = nn.Linear(cnn_dim + dino_dim + 1, dim, bias=False)
        self.cell_place_code = FourierEmbedding(3, dim, std=1.0)
        self.shape_kind = nn.Parameter(torch.randn(dim) * 0.02)
        self.match_in = nn.ModuleList(zero_init(nn.Linear(MATCHED, dim)) for _ in range(2))
        self.shape_noise_code = FourierEmbedding(1, dim, std=1.0)
        self.memory_blocks = nn.ModuleList(Block(dim, num_heads, mlp_mult) for _ in range(narrow_depth))
        self.read_blocks = nn.ModuleList(CrossBlock(dim, num_heads, mlp_mult) for _ in range(narrow_depth))
        self.time_blocks = nn.ModuleList(Block(dim, num_heads, mlp_mult) for _ in range(narrow_depth))
        self.time_rope = RoPE(dim // num_heads)
        self.norm = RMSNorm(dim)
        self.cell_read = nn.ModuleList(nn.ModuleList(MoveReader(dim) for _ in range(2)) for _ in range(rounds))
        self.cell_trust = nn.ModuleList(nn.ModuleList(nn.Sequential(nn.Linear(dim + MATCHED + 6, dim), nn.GELU(), zero_init(nn.Linear(dim, 1), almost=False)) for _ in range(2)) for _ in range(rounds))
        for trust in self.cell_trust:
            for head in trust:
                nn.init.constant_(head[-1].bias, TRUST_START)
        self.match_q, self.match_k, self.match_none = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, 1)
        self.match_offset, self.match_norm = zero_init(nn.Linear(dim, 3)), RMSNorm(dim)
        self.match_trust = nn.Sequential(nn.Linear(dim + 2, dim), nn.GELU(), zero_init(nn.Linear(dim, 1), almost=False))
        nn.init.constant_(self.match_trust[-1].bias, TRUST_START)
        self.round_code = nn.Parameter(torch.zeros(rounds, dim))
        self.object_key, self.cell_key = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.register_buffer("identity_6d", torch.tensor(IDENTITY_6D))

    def compile_blocks(self):
        for block in (*self.object_blocks, *self.wide_blocks, *self.memory_blocks, *self.read_blocks, *self.time_blocks, self.cell_place_code, self.place_code):
            block.compile(dynamic=True)

    def features(self, cnn):
        return cnn if self.encoder is None else self.encoder(cnn.permute(0, 3, 1, 2).float() / 127.5 - 1.0)

    def maps(self, cnn, context, xyz_map):
        T, side = context.shape[0], int(context.shape[1] ** 0.5)
        dino = context.transpose(1, 2).reshape(T, -1, side, side)
        return cnn, dino, torch.ones_like(xyz_map[:, :1]), xyz_map


    def looks(self, cnn, dino, inside):
        return self.cell_proj(torch.cat([cnn, dino, inside], -1))

    def match(self, xyz, at, turned, radius, camera, here, old):
        then_camera, at_frame, then_position, then_rotation = old[3:]
        with exact(at):
            with torch.no_grad():
                local = local_of(xyz, at, turned, radius) * radius[..., None, None]
                then = torch.einsum("fsij,fsnj->fsni", then_rotation.float(), local) + then_position.float()[:, :, None]
                shift = CNN_PIXEL / here.new_tensor(here.shape[-1:-3:-1]).float()
                here_at = on_image_at(camera, xyz) + shift
                where = on_image_at(then_camera[at_frame], then) + shift
            feature = nn.functional.normalize(sampled(here, here_at).permute(0, 2, 3, 1), dim=-1)
            return where, then, feature

    @staticmethod
    def looked(old, spot, then, volume, radius):
        _, then_xyz, then_inside, _, at_frame = old[:5]
        with exact(spot):
            with torch.no_grad():
                inside = sampled(then_inside[at_frame], spot).permute(0, 2, 3, 1)
                gap = ((sampled(then_xyz[at_frame], spot).permute(0, 2, 3, 1) - then) / radius[..., None, None]).clamp(-GAP_CLAMP, GAP_CLAMP) * inside
            return torch.cat([look_around(volume, spot), gap, inside], -1)

    @staticmethod
    def lifted(old, where, then, offset, radius):  # each cell's matched spot in the old frame, through that frame's depth and pose into the object frame
        _, then_xyz, then_inside, _, at_frame, then_position, then_rotation = old
        with torch.no_grad():
            moved = where + offset / where.new_tensor(then_xyz.shape[-1:-3:-1]).float()
            X = sampled(then_xyz[at_frame], moved).permute(0, 2, 3, 1)
            inside = sampled(then_inside[at_frame], moved).permute(0, 2, 3, 1)
            gap = ((X - then) / radius[..., None, None]).clamp(-GAP_CLAMP, GAP_CLAMP) * inside
            found = torch.einsum("fsji,fsnj->fsni", then_rotation.float(), X - then_position.float()[:, :, None]) / radius[..., None, None]
        return found, torch.cat([gap, inside], -1)

    def point_keys(self, features, weight):
        seen = weight > POINT_SEEN
        mean = features / weight.clamp_min(POINT_SEEN)[..., None]
        return self.match_k(self.match_norm(self.looks(mean[..., :-self.dino_dim], mean[..., -self.dino_dim:], seen[..., None].to(mean.dtype)))), seen

    def matched_point(self, looks, keys, seen, points, neighbours):  # the object model's read, by appearance only: which shape point each cell shows, or none (SAM-6D), and where on it around the best (EPOS)
        looks = self.match_norm(looks)
        logits = torch.einsum("fsnd,fsmd->fsnm", self.match_q(looks), keys).float() / self.dim ** 0.5
        logits = torch.cat([logits.masked_fill(~seen[:, :, None], NOT_A_POINT), self.match_none(looks).float()], -1)
        chance = logits.softmax(-1)
        best = chance[..., :-1].argmax(-1)
        around = neighbours[:, :, None].expand(-1, -1, best.shape[2], -1, -1).gather(3, best[..., None, None].expand(-1, -1, -1, 1, MATCH_TOP))[:, :, :, 0]
        mass = chance.gather(3, around)
        near = points.float()[:, :, None].expand(-1, -1, best.shape[2], -1, -1).gather(3, around[..., None].expand(-1, -1, -1, -1, 3))
        point = (mass[..., None] * near).sum(3) / mass.sum(-1, keepdim=True).clamp_min(1e-6) + MATCH_OFFSET * self.match_offset(looks).float()
        trust = self.match_trust(torch.cat([looks, mass.sum(-1, keepdim=True).to(looks.dtype), chance[..., -1:].to(looks.dtype)], -1)).float()[..., 0]
        return logits, point, trust

    def shape_keys(self, shape, shape_noise, radius):
        B, S, M = shape.shape[:3]
        keys = self.cell_place_code(shape / radius[..., None, None]) + self.shape_kind + self.shape_noise_code((shape_noise[..., None] + 0.005).log())[:, :, None]
        return keys.view(B * S, M, -1)

    def frames_step(self, frames, position, rotation, last_move, last_turn, maps, fine, context, patch_xyz, camera, focal, unit, radius, alive, shape, memory, memory_frames, remembers, reference, points, write, carried):
        clips = len(position) // len(frames)
        first = (frames == 0).repeat(clips)[:, None, None]
        token = self.first_token + self.feedback(torch.cat([last_move / radius[..., None], six_of(last_turn)], -1))
        predicted = position + torch.where(first, 0.0, radius[..., None] * self.predict_move(self.norm(token)).float())
        turn = rotation_of(self.predict_turn(self.norm(token)) + self.identity_6d)
        with exact(position):
            predicted_rotation = torch.where(first[..., None], rotation, rotation_of(six_of(turn @ rotation)))
        patches = self.patch_proj(context) + self.place_code(patch_xyz)
        place = self.place_code(predicted)
        among = (alive[:, None, :] | torch.eye(alive.shape[1], dtype=torch.bool, device=alive.device))[:, None]
        for object_block, wide_block in zip(self.object_blocks, self.wide_blocks):
            token = saved(wide_block, saved(object_block, token, None, attn_mask=among), patches, place)
        coarse = predicted + radius[..., None] * self.coarse_move(self.norm(token)).float()
        change = self.box_change(self.norm(token))
        box = box_around(coarse.detach(), radius, unit, camera, focal, change)
        at, turned = coarse, predicted_rotation
        rounds, inputs = [], []
        for r, (cell_read, cell_trust) in enumerate(zip(self.cell_read, self.cell_trust)):  # compare, correct, compare again from the corrected pose
            window = window_of(box.detach() if r == 0 else box_around(at.detach(), radius, unit, camera, focal, change.detach()))
            token = token + self.round_code[r]
            cnn, dino, inside, xyz = (crop(m, window, GRID) for m in maps)
            local = local_of(xyz, at.detach(), turned.detach(), radius)
            looks = self.looks(cnn, dino, inside)
            cells = looks + self.cell_place_code(local)
            F, S, N, D = cells.shape
            T = F // clips
            matched = [self.match(xyz, at.detach(), turned.detach(), radius, camera, fine, old) for old in reference]
            with exact(at):
                first_looks = [self.looked(old, where, then, volume_of(old[0], old[4], feature), radius) for old, (where, then, feature) in zip(reference, matched)]
            for match_in, each in zip(self.match_in, first_looks):
                cells = cells + match_in(each)
            token, by_frame, layers = self.narrow(token, cells, clips, F, S, T, N, D, shape, memory[r] if memory else None, memory_frames, remembers, frames)
            out = self.norm(token)
            final = by_frame.view(F, S, N, D)
            on_object = torch.sigmoid(torch.einsum("fsnd,fsd->fsn", self.cell_key(final), self.object_key(out)).float() / self.dim ** 0.5).detach() * inside[..., 0].float()
            normed = self.norm(final)
            if r == 0:
                round0 = (cnn, dino, xyz, on_object, camera, maps[3])
                features, weight = written(*round0, *write, radius, points) if carried is None else carried
                if carried is None:
                    features, weight = before(features, clips), before(weight, clips)
                keys, seen = self.point_keys(features, weight)
                neighbours = torch.cdist(points.float(), points.float()).topk(MATCH_TOP, -1, largest=False).indices
            match, point, model_trust = self.matched_point(looks, keys, seen, points, neighbours)
            read = [saved(reader, normed, old, where, then, feature, radius, first) for reader, old, (where, then, feature), first in zip(cell_read, reference, matched, first_looks)]
            offsets = [steps for steps, _ in read]
            with exact(position):
                lifts = [self.lifted(old, where, then, steps[:, :, -1], radius.float()) for old, (where, then, _), steps in zip(reference, matched, offsets)]
            trusts = [trust(torch.cat([normed, each, check.to(each.dtype), (steps[:, :, -1] - steps[:, :, -2]).detach() / MOVE_SCALE], -1)).float()[..., 0] for trust, (steps, each), (_, check) in zip(cell_trust, read, lifts)]
            weights = [torch.sigmoid(logit) * on_object * check[..., -1] for logit, (_, check) in zip(trusts, lifts)]
            with exact(position):
                at, fitted_rotation = fitted(torch.cat([found for found, _ in lifts] + [point], 2), xyz.float().repeat(1, 1, len(reference) + 1, 1),
                                             torch.cat(weights + [torch.sigmoid(model_trust) * on_object], 2), at.float(), turned.float(), radius.float())
                turned = torch.where(first[..., None], rotation, rotation_of(six_of(fitted_rotation)))
            rounds.append((at, turned, torch.stack([where for where, _, _ in matched], 2), torch.stack(offsets, 2), xyz, window, torch.stack(trusts, 2), match, point, model_trust))
            inputs.append(layers)
        cells = by_frame.view(F, S, N, D)
        mask = torch.einsum("fsnd,fsd->fsn", self.cell_key(cells), self.object_key(out)) / self.dim ** 0.5
        kept = {"position": at, "rotation": turned, "predicted": predicted, "coarse": coarse, "box": box, "window": window,
                "rounds_position": torch.stack([r[0] for r in rounds], 2), "rounds_rotation": torch.stack([r[1] for r in rounds], 2),
                "rounds_where": torch.stack([r[2] for r in rounds], 2), "rounds_offset": torch.stack([r[3] for r in rounds], 2),
                "rounds_xyz": torch.stack([r[4] for r in rounds], 2), "rounds_window": torch.stack([r[5] for r in rounds], 2), "rounds_trust": torch.stack([r[6] for r in rounds], 2),
                "rounds_match": torch.stack([r[7] for r in rounds], 2), "rounds_point": torch.stack([r[8] for r in rounds], 2), "rounds_model_trust": torch.stack([r[9] for r in rounds], 2),
                "point_seen": seen, "mask": mask.view(F, S, GRID, GRID)}
        return kept, inputs, round0

    def narrow(self, token, cells, clips, F, S, T, N, D, shape, memory, memory_frames, remembers, frames):
        cells = cells.view(clips, T, S, N, D).transpose(1, 2).reshape(clips * S, T * N, D)
        seen_frames = torch.cat([memory_frames, frames])
        if memory is None and T > 1:
            mask = remembered_cells(remembers, N, shape.shape[1])
        else:
            mask = torch.cat([remembers.new_ones(clips * S, T * N, shape.shape[1]), remembers.repeat_interleave(N, 1).repeat_interleave(N, 2)], 2)[:, None]
        time_mask = remembers[:, None]
        when = self.time_rope(seen_frames[None])
        layers = []
        for layer, (memory_block, read_block, time_block) in enumerate(zip(self.memory_blocks, self.read_blocks, self.time_blocks)):
            cell_memory, token_memory = memory[layer] if memory else (None, None)
            layer_cells = cells
            cells = saved(memory_block, cells, None, shape if cell_memory is None else torch.cat([shape, cell_memory], 1), mask)
            by_frame = cells.view(clips, S, T, N, D).transpose(1, 2).reshape(F * S, N, D)
            token = saved(read_block, token.reshape(F * S, 1, D), by_frame).view(F, S, D)
            timeline = token.view(clips, T, S, D).transpose(1, 2).reshape(clips * S, T, D)
            layers.append((layer_cells, timeline))
            timeline = saved(time_block, timeline, when, token_memory, time_mask)
            token = timeline.view(clips, S, T, D).transpose(1, 2).reshape(F, S, D)
        return token, by_frame, layers

    def forward(self, context, patch_xyz, cnn, xyz_map, camera, focal, unit, radius, alive, shape, shape_noise, frame_position, frame_rotation, last_move, last_turn, reference_position, reference_rotation):
        B, T = context.shape[:2]
        points = (shape / radius[..., None, None]).repeat_interleave(T, 0)
        shape = self.shape_keys(shape, shape_noise, radius)
        context, patch_xyz, cnn, xyz_map, camera, focal, frame_position, frame_rotation, last_move, last_turn, reference_position, reference_rotation = (
            x.flatten(0, 1) for x in (context, patch_xyz, cnn, xyz_map, camera, focal, frame_position, frame_rotation, last_move, last_turn, reference_position, reference_rotation))
        cnn = self.features(cnn)
        radius, alive = (x.repeat_interleave(T, 0) for x in (radius, alive))
        every = torch.arange(T, device=radius.device)
        maps, fine = self.maps(cnn, context, xyz_map), nn.functional.normalize(cnn.float(), dim=1).bfloat16()
        S, clip_at = reference_position.shape[1], torch.arange(B, device=radius.device)[:, None] * T
        before_at = (clip_at + every.sub(1).clamp(min=0)).flatten()[:, None]
        row = torch.cat([every[:1], every[2:]])
        earlier = (lambda x: x.view(B, T, *x.shape[1:])[:, :T - 1].flatten(0, 1))
        views, seen = viewed(reference_position.view(B, T, S, 3)[:, row].flatten(0, 1), reference_rotation.view(B, T, S, 3, 3)[:, row].flatten(0, 1), earlier(camera), earlier(maps[3]), earlier(radius))
        key, remembers = keyframes(views.view(B, T - 1, S, 9).transpose(0, 1).flatten(1, 2), seen.view(B, T - 1, S).transpose(0, 1).flatten(1, 2))
        key = key.view(T, B, S).transpose(0, 1)
        key_at = (clip_at[..., None] + torch.where(key == 0, 0, key + 1)).flatten(0, 1)
        objects = torch.arange(S, device=radius.device)
        flat = (fine, maps[3], maps[2], camera)
        reference = [(*flat, before_at, reference_position, reference_rotation),
                     (*flat, (clip_at[..., None] + key).flatten(0, 1), reference_position[key_at, objects], reference_rotation[key_at, objects])]
        written_at = (clip_at + torch.cat([every[:1], every[2:], every[-1:]])).flatten()
        kept, _, _ = self.frames_step(every, frame_position, frame_rotation, last_move, last_turn, maps, fine, context, patch_xyz,
                                      camera, focal, unit.repeat_interleave(T)[:, None], radius, alive, shape, None, every[:0], remembers, reference,
                                      points, (reference_position[written_at], reference_rotation[written_at]), None)
        return {k: x.view(B, T, *x.shape[1:]) for k, x in kept.items()} | {"key": key}

    def rollout(self, context, patch_xyz, cnn, xyz_map, camera, focal, unit, radius, alive, shape, shape_noise, start_position):
        B, T = context.shape[:2]
        points = shape / radius[..., None, None]
        shape = self.shape_keys(shape, shape_noise, radius)
        cnn = self.features(cnn.flatten(0, 1))
        flat_maps, flat_fine = self.maps(cnn, context.flatten(0, 1), xyz_map.flatten(0, 1)), nn.functional.normalize(cnn.float(), dim=1).bfloat16()
        maps, fine = [m.view(B, T, *m.shape[1:]) for m in flat_maps], flat_fine.view(B, T, *flat_fine.shape[1:])
        flat = (flat_fine, flat_maps[3], flat_maps[2], camera.flatten(0, 1))
        position = start_position
        rotation = torch.eye(3, device=radius.device).expand(*position.shape[:2], 3, 3)
        last_move, last_turn = torch.zeros_like(position), rotation
        clip_at, S = torch.arange(B, device=radius.device)[:, None] * T, position.shape[1]
        poses, views, kept_frames, key = [(position, rotation)], [], torch.zeros(0, B * S, dtype=torch.bool, device=radius.device), torch.zeros(B, S, dtype=torch.long, device=radius.device)
        inputs, kept = [], []
        carried = (torch.zeros(*points.shape[:3], self.cell_proj.in_features - 1, device=radius.device), torch.zeros(points.shape[:3], device=radius.device))
        for frame in range(T):
            remembered = torch.zeros(0, B * S, dtype=torch.bool, device=radius.device)
            if frame:
                view, seen = viewed(*poses[-1], camera[:, frame - 1], maps[3][:, frame - 1], radius)
                views.append(view.flatten(0, 1))
                kept_frames, key, remembered = key_step(torch.stack(views), seen.flatten(), kept_frames)
                key = key.view(B, S)
            memory_frames = remembered.any(1).nonzero()[:, 0]
            remembers = torch.cat([remembered[memory_frames].T, remembered.new_ones(B * S, 1)], 1)[:, None]
            memory = [[tuple(torch.cat([inputs[f][r][layer][part] for f in memory_frames.tolist()], 1) for part in range(2)) for layer in range(len(self.memory_blocks))] for r in range(len(self.round_code))] if frame else None
            key_position = torch.stack([p for p, _ in poses])[key, torch.arange(B, device=radius.device)[:, None], torch.arange(S, device=radius.device)]
            key_rotation = torch.stack([r for _, r in poses])[key, torch.arange(B, device=radius.device)[:, None], torch.arange(S, device=radius.device)]
            reference = [(*flat, clip_at + max(frame - 1, 0), position, rotation),
                         (*flat, clip_at + key, key_position, key_rotation)]
            out, this, round0 = self.frames_step(torch.tensor([frame], device=radius.device), position, rotation, last_move, last_turn,
                                         [m[:, frame] for m in maps], fine[:, frame], context[:, frame], patch_xyz[:, frame], camera[:, frame], focal[:, frame], unit[:, None],
                                         radius, alive, shape, memory, memory_frames, remembers, reference, points, None, carried)
            out["key"] = key
            inputs.append(this)
            kept.append(out)
            new_position, new_rotation = out["position"], out["rotation"]
            carried = tuple(a + b for a, b in zip(carried, written(*round0, new_position, new_rotation, radius, points)))
            del out["rounds_match"]
            if frame:
                with exact(position):
                    last_move, last_turn = new_position - position, rotation_of(six_of(new_rotation @ rotation.transpose(-1, -2)))
            position, rotation = new_position, new_rotation
            if frame:
                poses.append((position, rotation))
        return {k: torch.stack([o[k] for o in kept], 1) for k in kept[0]}
