# box: Pi4's own motion part, frozen: where every pixel of one frame is in the other frames; and the one rigid move that explains the matches of a thing
import importlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from genpoint3d.model.kept_once import lens, points_in_world
from genpoint3d.model.pi4_layers import BLOCKS, part

DECODER, TRACKING = importlib.import_module("pi4_parts.decoder"), importlib.import_module("pi4_parts.heads.tracking")
PATCH = 16
EVERY = 2
SEEN, OFF, STILL = 0.5, 0.03, 2.0
MATCHES, TRIES, LEAST = 256, 64, 6
PIXEL, BENT, LOOKS, DEEP_LOOKS, ROUNDS = 0.5, 0.05, 20.0, 15.0, 8
SIDEWAYS, ALONG, SPEEDS_UP = 0.02, 0.05, 0.3


class Matches(nn.Module):
    def __init__(self):
        super().__init__()
        weights = load_file(hf_hub_download("yyfz233/Pi4", "model.safetensors"))
        self.motion, self.tracker = DECODER.MotionDecoder(), TRACKING.Tracker()
        self.motion.load_state_dict(part(weights, "motion_decoder.")); self.tracker.load_state_dict(part(weights, "tracker."))

    # box: Pi4's motion model: one note for each patch of each frame
    def notes(self, start, geometry, pictures):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.motion(start.float(), geometry, BLOCKS.patch_positions(len(start), *[n // PATCH for n in pictures.shape[2:]], start.device), 1, len(start))[:, 5:].float()

    # what the tracker compares of every frame: Pi4's motion notes together with the picture itself
    def looks(self, start, notes, pictures):
        T, (height, width) = len(start), pictures.shape[2:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            motion = self.tracker.proj(self.motion(start.float(), notes, BLOCKS.patch_positions(T, height // PATCH, width // PATCH, start.device), 1, T)[:, 5:].float())
            coarse = torch.cat([self.tracker.motion_features(BLOCKS.feature_pyramid(one, height, width, 4))[0] for one in motion.split(1)])
            fine = self.tracker.rgb_encoder((pictures + 1) / 2)
            return torch.cat([self.tracker.head.fmap_conv(one) for one in torch.cat([coarse.to(fine.dtype), fine], 1).split(1)])

    # box: from each frame asked, where its pixels are in every frame, and whether they are seen there
    def forward(self, start, notes, pictures, asked):
        features, T, found = self.looks(start, notes, pictures).cpu(), len(start), []
        for t in asked:
            order = (torch.arange(T) + t) % T
            with torch.autocast("cuda", dtype=torch.bfloat16):
                there, seen, _ = self.tracker.head(features[None, order])
            back = order.argsort().to(there.device)
            found.append((there[0, back, ::EVERY, ::EVERY], seen[0, back, ::EVERY, ::EVERY].sigmoid()))
        return [torch.stack(one) for one in zip(*found)]

    # box: the flow map: how far each pixel moves to the next frame (the last frame: to the one before), and whether it is seen there
    def flow(self, start, notes, pictures):
        T, (height, width) = len(start), pictures.shape[2:]
        pairs = torch.tensor([[t, t + 1 if t + 1 < T else t - 1] for t in range(T)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            there, seen, _ = self.tracker.head(self.looks(start, notes, pictures)[pairs].cpu())
        row, column = torch.meshgrid(*[torch.arange(n, device=start.device) for n in (height, width)], indexing="ij")
        return torch.cat([(there[:, 1].float() - torch.stack([column, row], -1)).permute(0, 3, 1, 2), seen[:, 1:].float().sigmoid()], 1)


def rigid(a, b, weight):
    share = (weight / weight.sum(-1, keepdim=True).clamp_min(1e-6))[..., None]
    mean_a, mean_b = [(share * one).sum(-2, keepdim=True) for one in (a, b)]
    left, _, right = torch.linalg.svd((share * (a - mean_a)).mT @ (b - mean_b))
    flip = torch.ones_like(left[..., 0]); flip[..., 2] = torch.linalg.det(right.mT @ left.mT).sign()
    turn = right.mT @ (flip[..., None] * left.mT)
    return turn, (mean_b - mean_a @ turn.mT)[..., 0, :]


# three matches at a time say a move; the one most matches agree with is fitted again on those that do
def robust(a, b, good, away):
    drawn = torch.multinomial(good.float() + 1e-9, 3 * TRIES, replacement=True)
    take = lambda one: one.gather(1, drawn[..., None].expand(-1, -1, 3)).reshape(len(a), TRIES, 3, 3)
    turn, shift = rigid(take(a), take(b), torch.ones(len(a), TRIES, 3, device=a.device))
    agree = ((a[:, None] @ turn.mT + shift[:, :, None] - b[:, None]).norm(dim=-1) < OFF * away[:, None, None]) & good[:, None]
    best = agree.sum(2).argmax(1)
    return rigid(a, b, agree[torch.arange(len(a), device=a.device), best].float())


# the move is moved on until the thing lands on its matches in the picture, which are surer than its depth, while keeping to its depth
def landed(moves, a, spot, seen_far, good, cameras, focal, middle):
    pose, many = cameras @ moves, good.sum(-1, keepdim=True).clamp_min(1)
    for _ in range(ROUNDS):
        there = torch.einsum("...ij,...nj->...ni", pose[..., :3, :3], a) + pose[..., None, :3, 3]
        x, y, z = there[..., 0], there[..., 1], there[..., 2].clamp_min(0.1)
        heart = (there * good[..., None]).sum(-2, keepdim=True) / many[..., None]
        arm = there - heart
        none = torch.zeros_like(z)
        turned = torch.stack([torch.stack([none, -arm[..., 2], arm[..., 1]], -1), torch.stack([arm[..., 2], none, -arm[..., 0]], -1), torch.stack([-arm[..., 1], arm[..., 0], none], -1)], -1)
        shifts = torch.cat([turned, torch.eye(3, device=a.device).expand_as(turned)], -1)
        off = torch.stack([(x / z * focal[..., 0] + middle[..., 0] - spot[..., 0]) / PIXEL, (y / z * focal[..., 1] + middle[..., 1] - spot[..., 1]) / PIXEL, (z / seen_far).log() / BENT], -1)
        slope = torch.stack([focal[..., 0, None] / PIXEL * (shifts[..., 0, :] - (x / z)[..., None] * shifts[..., 2, :]) / z[..., None], focal[..., 1, None] / PIXEL * (shifts[..., 1, :] - (y / z)[..., None] * shifts[..., 2, :]) / z[..., None], shifts[..., 2, :] / z[..., None] / BENT], -2)
        trust = good[..., None] / many[..., None] * torch.tensor([LOOKS, LOOKS, DEEP_LOOKS], device=a.device) / (1 + off.square())
        system = torch.einsum("...nki,...nk,...nkj->...ij", slope, trust, slope) + torch.diag_embed(torch.tensor([10.0, 10.0, 10.0, 0.01, 0.01, 0.01], device=a.device))
        step = -torch.linalg.solve(system.double(), torch.einsum("...nki,...nk,...nk->...i", slope, trust, off).double()).float()
        turn = torch.linalg.matrix_exp(torch.stack([torch.stack([none[..., 0], -step[..., 2], step[..., 1]], -1), torch.stack([step[..., 2], none[..., 0], -step[..., 0]], -1), torch.stack([-step[..., 1], step[..., 0], none[..., 0]], -1)], -2))
        new = pose.clone()
        new[..., :3, :3] = turn @ pose[..., :3, :3]
        new[..., :3, 3] = ((pose[..., None, :3, 3] - heart) @ turn.mT + heart)[..., 0, :] + step[..., 3:]
        pose = torch.where((many >= LEAST)[..., None], new, pose)
    return torch.linalg.inv(cameras) @ pose


# box: while a thing is hidden it keeps its speed: the smoothest path through where it was fitted, a far fit trusted less, most of all in how far away it is
def smoothed(path, known, eyes):
    count, T = path.shape[:2]
    ray = path - eyes
    away = ray.norm(dim=-1, keepdim=True).clamp_min(0.1)
    along = (ray / away)[..., None] @ (ray / away)[..., None, :]
    eye = torch.eye(3, device=path.device)
    sure = (along / ALONG ** 2 + (eye - along) / SIDEWAYS ** 2) / away[..., None] ** 2 * known[..., None, None]
    bend = torch.zeros(T, T, device=path.device)
    for t in range(1, T - 1):
        turn = torch.zeros(T, device=path.device); turn[t - 1:t + 2] = torch.tensor([1.0, -2.0, 1.0], device=path.device)
        bend += turn[:, None] * turn / SPEEDS_UP ** 2
    system = torch.einsum("st,ij->sitj", bend, eye).expand(count, T, 3, T, 3).clone()
    moment = torch.arange(T, device=path.device)
    system[:, moment, :, moment] += sure.transpose(0, 1)
    lone = known.sum(1) < 2
    made = torch.linalg.solve(system.reshape(count, 3 * T, 3 * T).double() + 1e-6 * torch.eye(3 * T, device=path.device), torch.einsum("ntij,ntj->nti", sure, path).reshape(count, 3 * T).double()).float().reshape(count, T, 3)
    return torch.where(lone[:, None, None], path, made)


# box: one rigid move for each thing that could move, in every frame, counted from the first frame it is seen; where it is hidden, it goes on as it went
def fitted_moves(b, depth, names, bodies, asked, xy, seen):
    T, height, width = depth.shape
    world, (focal, middle), device = points_in_world(depth, b["rays"], b["world_to_camera"]), lens(b["rays"]), depth.device
    small = names[:, ::EVERY, ::EVERY]
    moves, known = torch.eye(4, device=device).repeat(len(bodies), T, 1, 1), torch.zeros(len(bodies), T, dtype=torch.bool, device=device)
    picked = torch.zeros(len(bodies), MATCHES, 3, dtype=torch.long, device=device)
    for i, body in enumerate(bodies.tolist()):
        mine = small[asked] == body
        home = mine.flatten(1).sum(1).argmax()
        places = mine[home].nonzero()
        picked[i] = F.pad(places[torch.randint(len(places), (MATCHES,), device=device)], (1, 0), value=home.item())
    q, y, x = picked.unbind(-1)
    a = world[asked[q], y * EVERY, x * EVERY]
    spot, there = xy[q, :, y, x].float().transpose(1, 2), seen[q, :, y, x].transpose(1, 2) > SEEN
    column, row = spot.round().long().unbind(-1)
    inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
    t = torch.arange(T, device=device)[None, :, None]
    column, row = column.clamp(0, width - 1), row.clamp(0, height - 1)
    good = there & inside & (names[t, row, column] == bodies[:, None, None])
    to = world[t, row, column]
    away = depth[t, row, column].masked_fill(~good, torch.nan).nanmedian(2).values.nan_to_num(1)
    known = good.sum(2) >= LEAST
    from_there = a[:, None].expand(-1, T, -1, -1)
    turn, shift = robust(from_there.flatten(0, 1), to.flatten(0, 1), good.flatten(0, 1), away.flatten())
    moves[..., :3, :3], moves[..., :3, 3] = turn.reshape(-1, T, 3, 3), shift.reshape(-1, T, 3)
    moves = landed(moves, from_there, spot, depth[t, row, column], good, b["world_to_camera"][None].expand(len(bodies), -1, -1, -1), focal[None, :, None], middle[None, :, None])
    eye = torch.einsum("tij,ntkj->ntki", b["world_to_camera"][:, :3, :3], from_there) + b["world_to_camera"][:, None, :3, 3]
    apart = (eye[..., :2] / eye[..., 2:].clamp_min(0.1) * focal[:, None] + middle[:, None] - spot).norm(dim=-1).masked_fill(~good, torch.nan).nanmedian(2).values
    moment = torch.arange(T, device=device)
    nearest = ((moment[:, None] - moment).abs() + 1000 * ~known[:, None]).argmin(2)
    moves = moves.gather(1, nearest[..., None, None].expand(-1, -1, 4, 4))
    first = known.int().argmax(1)
    heart = a.mean(1)
    path = torch.einsum("ntij,nj->nti", moves[..., :3, :3], heart) + moves[..., :3, 3]
    moves[..., :3, 3] += torch.where(known[..., None], 0, smoothed(path, known, torch.linalg.inv(b["world_to_camera"])[:, :3, 3]) - path)
    moves = moves @ torch.linalg.inv(moves[torch.arange(len(bodies), device=device), first])[:, None]
    return moves, known, torch.where(known, apart, 0).amax(1) > STILL
