import torch
from torch import nn
from torchvision.ops import roi_align

from genpoint3d.data.traj_scale import TRAJ_SCALE_DISP
from genpoint3d.model.tracker.layers import Block, CrossBlock, FourierEmbedding, RMSNorm, zero_init
from genpoint3d.week14.train.model.BasicEncoder import BasicEncoder

IDENTITY_6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
GRID = 16
MARGIN = 1.3
NEAR_M = 0.05
OUTSIDE = -20.0
BOX_LOW, BOX_HIGH = -1.0, 2.0
BACKPROP_FRAMES = 8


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
    with exact(rotation):
        return carried_exact(rotation.float(), position.float(), anchor.float(), query_t)


def carried_exact(rotation, position, anchor, query_t):
    B, T, S = rotation.shape[:3]
    N = anchor.shape[1]
    rotation_at_query = rotation.gather(1, query_t[:, :, None, None, None].expand(B, N, S, 3, 3))
    position_at_query = position.gather(1, query_t[:, :, None, None].expand(B, N, S, 3))
    local = torch.einsum("bnsji,bnsj->bnsi", rotation_at_query, anchor[:, :, None] - position_at_query)
    world = torch.einsum("btsij,bnsj->btnsi", rotation, local) + position[:, :, None]
    return (world - anchor[:, None, :, None]) / TRAJ_SCALE_DISP


def membership(windows, masks, none, query_t, uv):
    N, S = query_t.shape[1], windows.shape[2]
    window, mask = windows[0, query_t[0]], masks[0, query_t[0]]
    lo, hi = window[..., :2], window[..., 2:]
    inside = ((uv[0, :, None] >= lo) & (uv[0, :, None] <= hi)).all(-1)
    at = ((uv[0, :, None] - lo) / (hi - lo).clamp_min(1e-6) * 2 - 1).reshape(N * S, 1, 1, 2)
    logit = nn.functional.grid_sample(mask.reshape(N * S, 1, GRID, GRID), at, align_corners=False).view(N, S)
    logit = torch.where(inside, logit, torch.full_like(logit, OUTSIDE))
    return torch.cat([logit, none.expand(N, 1)], -1)[None]


def box_around(position, radius, unit, camera, focal, change):
    with exact(position):
        on_image = torch.einsum("ij,sj->si", camera[:, :3], position.float()) + camera[:, 3]
        depth = on_image[:, 2].clamp_min(NEAR_M)
        half = focal[None] * (radius * unit / depth)[:, None]
        change = change.float()
        centre = on_image[:, :2] / depth[:, None] + change[:, :2] * half
        half = half * change[:, 2:].exp()
        return torch.cat([centre - half, centre + half], -1).clamp(BOX_LOW, BOX_HIGH)


def window_of(box):
    centre, half = (box[:, :2] + box[:, 2:]) / 2, MARGIN * (box[:, 2:] - box[:, :2]) / 2
    return torch.cat([centre - half, centre + half], -1)


def crop(image, window, size):
    boxes = torch.cat([torch.zeros_like(window[:, :1]), window * window.new_tensor([image.shape[-1], image.shape[-2]]).repeat(2)], -1)
    return roi_align(image[None].float(), boxes, size, aligned=True)


class Tracker(nn.Module):
    def __init__(self, dim=256, wide_depth=2, narrow_depth=3, num_heads=4, mlp_mult=3, dino_dim=384, cnn_dim=128):
        super().__init__()
        self.dim = dim
        self.cnn = BasicEncoder(cnn_dim).requires_grad_(False)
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
        self.window_kind = nn.Parameter(torch.randn(3, dim) * 0.02)
        self.match_blocks = nn.ModuleList(CrossBlock(dim, num_heads, mlp_mult) for _ in range(narrow_depth))
        self.read_blocks = nn.ModuleList(CrossBlock(dim, num_heads, mlp_mult) for _ in range(narrow_depth))
        self.norm = RMSNorm(dim)
        self.move, self.turn = zero_init(nn.Linear(dim, 3)), zero_init(nn.Linear(dim, 6))
        self.object_key, self.cell_key = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.none = nn.Parameter(torch.zeros(()))
        self.register_buffer("identity_6d", torch.tensor(IDENTITY_6D))

    def load_cnn(self, path):
        self.cnn.load_state_dict({k[len("fnet."):]: v for k, v in torch.load(path, map_location="cpu").items() if k.startswith("fnet.")})

    @torch.no_grad()
    def cnn_maps(self, frames):
        return torch.stack([self.cnn(f[None].permute(0, 3, 1, 2).float() / 127.5 - 1.0)[0] for f in frames])

    def cell_tokens(self, cnn, dino, inside, xyz, position, rotation, radius):
        with exact(position):
            local = torch.einsum("sji,snj->sni", rotation.float(), xyz.float() - position.float()[:, None]) / radius[:, None, None]
        return self.cell_proj(torch.cat([cnn, dino, inside], -1)) + self.cell_place_code(local)

    def step(self, frame, token, position, rotation, last_move, last_turn, last_window, first_window, maps, patches, patch_xyz, camera, focal, unit, radius):
        if frame:
            token = token + self.feedback(torch.cat([last_move / radius[:, None], six_of(last_turn)], -1))
            predicted = position + last_move + radius[:, None] * self.predict_move(self.norm(token)).float()
            turn = rotation_of(self.predict_turn(self.norm(token)) + self.identity_6d)
            with exact(position):
                predicted_rotation = rotation_of(six_of(turn @ last_turn @ rotation))
        else:
            predicted, predicted_rotation = position, rotation
        patches = self.patch_proj(patches)[None] + self.place_code(patch_xyz)[None]
        place = self.place_code(predicted)[None]
        for object_block, wide_block in zip(self.object_blocks, self.wide_blocks):
            token = wide_block(object_block(token[None], None), patches, place)[0]
        coarse = predicted + radius[:, None] * self.coarse_move(self.norm(token)).float()
        box = box_around(coarse.detach(), radius, unit, camera, focal, self.box_change(self.norm(token)))
        window = window_of(box.detach())
        cnn, dino, inside, xyz = (crop(m, window, GRID).flatten(2).transpose(1, 2) for m in maps)
        cells = self.cell_tokens(cnn, dino, inside, xyz, coarse.detach(), predicted_rotation.detach(), radius)
        if frame:
            remembered = torch.cat([first_window + self.window_kind[0], last_window + self.window_kind[1]], 1)
        else:
            remembered = cells + self.window_kind[2]
        for match_block, read_block in zip(self.match_blocks, self.read_blocks):
            cells = match_block(cells, remembered)
            token = read_block(token[:, None], cells)[:, 0]
        out = self.norm(token)
        with exact(position):
            new_position = coarse + torch.einsum("sij,sj->si", predicted_rotation, radius[:, None] * self.move(out).float())
        if frame:
            turn = rotation_of(self.turn(out) + self.identity_6d)
            with exact(position):
                new_rotation = rotation_of(six_of(predicted_rotation @ turn))
                new_turn = rotation_of(six_of(new_rotation @ rotation.transpose(1, 2)))
            new_move = new_position - position
        else:
            new_rotation, new_turn, new_move = rotation, last_turn, last_move
        mask = torch.einsum("snd,sd->sn", self.cell_key(cells), self.object_key(out)) / self.dim ** 0.5
        this_window = self.cell_tokens(cnn, dino, inside, xyz, new_position.detach(), new_rotation.detach(), radius)
        return token, new_position, new_rotation, new_move, new_turn, this_window, predicted, coarse, box, window, mask

    def forward(self, context, patch_xyz, frames, xyz_map, camera, focal, unit, start_position, radius):
        context, patch_xyz, frames, xyz_map, camera, focal, start_position, radius = (
            x[0] for x in (context, patch_xyz, frames, xyz_map, camera, focal, start_position, radius))
        T, S, side = context.shape[0], start_position.shape[0], int(context.shape[1] ** 0.5)
        cnn = self.cnn_maps(frames)
        dino = context.transpose(1, 2).reshape(T, -1, side, side)
        ones = torch.ones_like(xyz_map[:, :1])
        token = self.first_token.expand(S, -1)
        position, rotation = start_position, torch.eye(3, device=radius.device).expand(S, 3, 3)
        last_move, last_turn = torch.zeros_like(position), rotation
        last_window = first_window = None
        kept = {k: [] for k in ("position", "rotation", "predicted", "coarse", "box", "window", "mask")}
        for frame in range(T):
            if frame and frame % BACKPROP_FRAMES == 0:
                token, last_window, first_window = token.detach(), last_window.detach(), first_window.detach()
            maps = [cnn[frame], dino[frame], ones[frame], xyz_map[frame]]
            token, position, rotation, last_move, last_turn, last_window, predicted, coarse, box, window, mask = self.step(
                frame, token, position.detach(), rotation.detach(), last_move.detach(), last_turn.detach(), last_window, first_window, maps,
                context[frame], patch_xyz[frame], camera[frame], focal[frame], unit, radius)
            if frame == 0:
                first_window = last_window
            for k, x in zip(kept, (position, rotation, predicted, coarse, box, window, mask.view(S, GRID, GRID))):
                kept[k].append(x)
        return {k: torch.stack(x)[None] for k, x in kept.items()} | {"none": self.none}
