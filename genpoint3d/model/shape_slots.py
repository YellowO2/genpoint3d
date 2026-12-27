import argparse
import gc
import itertools
import math
import os
import time
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import mujoco
import numpy as np
import open3d as o3d
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh
from scipy.optimize import linear_sum_assignment
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, Dataset

from genpoint3d.data.clips import Truth
from genpoint3d.evaluate import score as tracking
from genpoint3d.model.data import MOVI, SCRATCH, listed
from genpoint3d.model.pi4_layers import BLOCKS, LastPasses, Pi4Extended
from genpoint3d.model.world import built, corners

SOLIDS = SCRATCH.parent / "data/shape_truth/solid"
CUBOIDS = SCRATCH.parent / "data/shape_truth/cuboid"
FRAMES, PATCHES, NOTE = 24, 24, 1024
SLOTS, LAYERS, WIDTH, HEADS = 32, 6, 256, 8
SURFACE, AROUND, MARGIN = 16384, 32768, 0.1
FRAME_POINTS, SCORE_POINTS, MATCH_POINTS, MATCH_STRIDE = 512, 4096, 64, 4
FLOOR_RADIUS, FLOOR_THICK = 10.0, 1.0
RATE, PI4_RATE, WARM_UP, SHAPES_IN, SCORED, SCORED_EARLY = 3e-4, 1e-4, 100, 1000, 50, (100, 300)
AVERAGE, BAR = 0.999, 0.9
PER_CLIP = ("iou", "mask_iou", "apd_moving_seen", "apd_moving_hidden", "turning", "body_place_cm", "body_place_scaled_cm", "direction", "distance", "distance_scaled")
METRES, SIZE, SIZE_RANGE = 10.0, 0.5, 5.0
SHAPE_WEIGHTS = dict(surface=3.2, inside=0.2, overlap=5.0, used=0.02, fewer=1.26)
COPY_WEIGHTS = dict(box=5.0, knobs=1.0, used=1.0)
WEIGHTS = dict(there=1.0, place=1.0, turning=1.0)
MASK_WEIGHT, MASK = 1.0, 96
LENS, PI4_METRES, AROUND_IT = 1.094, 6.0, 5
LOOK_POINTS, LOOK_BLOCKS, LOOKS, NEAREST = 32, 4, 3, 0.1
FIXED_PATHS = Path(__file__).parents[1] / "inputs/fixed_paths.npy"
OUTLINE_WEIGHTS = dict(cover=1.0, stay=1.0)
LABELS, ON_BODY, OUTLINE_FRAMES, RAYS, ALONG, ABOUT = 384, 512, 8, 32, 16, 256
SCALES, ZERO_SCALE = (0.1, 10.0), 0.4
BODY_TRACKS, FLOOR_TRACKS, FPS, AWAY = 512, 4096, 12.0, 1e6
CLOSE, SOFT, SHARING, WITHIN = 0.05, 1e-3, 0.01, 0.1
OWNS_ENOUGH = 24 / 4096
MOVES, MOVES_BY, MOVES_AT_START, MOVES_WEIGHT = 2.0, 0.1, 3.0, 1.0
MOVES_FAR = 2.0
IN_AIR = 0.25
FAR, FAR_CELLS = 30.0, 8
MOVED_WEIGHT, MOVED_POINTS, ANY_SCALE = 1.0, 256, 2.0
PIECE_SAMPLES = 512
CHECK_SHAPES, CHECK_ROUNDS, CHECK_POINTS, CHECK_SAMPLES, CHECK_SPREAD, CHECK_WORST = 16, 25, 256, 16384, 3.0, 0.35
KNOBS, HAIRLINE, STRAIGHT = 8, 0.05, 2e-4
START = torch.tensor([[0, 0, 0, 0, -3, 0, 0, -2, 1, 0, 0, 0, 1, 0, x + more, y + more, z + more, 2.0] for more in (0, 0.1) for x in (-0.25, 0.25) for y in (-0.25, 0.25) for z in (-0.25, 0.25)])
SAME_BOX = torch.from_numpy(np.array([w for w in (np.eye(3)[list(order)] * signs for order in itertools.permutations(range(3)) for signs in itertools.product((1, -1), repeat=3)) if np.linalg.det(w) > 0])).float()


def turn_from_6d(six):
    a = F.normalize(six[..., :3], dim=-1)
    b = F.normalize(six[..., 3:] - (a * six[..., 3:]).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.linalg.cross(a, b)], -1)


def squashed(x):
    return x / (1 + x * x).sqrt()


def share(x):
    return (1 + squashed(x)) / 2


def length(x, y):
    return (x * x + y * y + 1e-12).sqrt()


def arc(high, bend):
    angle = (bend.abs() + STRAIGHT) * torch.pi / 2
    return torch.where(bend >= 0, 1.0, -1.0), angle, high / 2, high / 2 / angle.sin()


def half_width(size, dilate, taper):
    return size[..., 0] / 2 + (taper - 1).clamp_min(0) * size[..., :2].amin(-1) / 2 + dilate


def no_hole(knobs):
    wide, deep, _, _, dilate, taper, _, hollow = knobs.unbind(-1)
    return (hollow < HAIRLINE) | (hollow * taper.clamp_min(1) * torch.minimum(wide, deep) / 2 < dilate)


def bent(points, knobs):
    x, y, z = points.unbind(-1)
    side, angle, half, radius = arc(knobs[..., 2], knobs[..., 6])
    past = z - torch.maximum(torch.minimum(z, half), -half)
    at, out = (z - past) / half * angle, radius + x * side
    return torch.stack([(radius * angle.cos() - out * at.cos() + past * at.sin()) * side, y, out * at.sin() + past * at.cos()], -1)


def unbent(x, z, high, bend):
    side, angle, half, radius = arc(high, bend)
    x, sin, cos = x * side, angle.sin(), angle.cos()
    middle = radius * cos
    out = x - middle
    at = torch.atan2(z, -out)
    along = (at / angle).clamp(-1, 1) * half
    ring = length(out, z) - radius
    over, under = z - half, z + half
    new_x = torch.where(at > angle, over * sin - x * cos, torch.where(at < -angle, -x * cos - under * sin, ring))
    new_z = torch.where(at > angle, half + x * sin + over * cos, torch.where(at < -angle, under * cos - x * sin - half, along))
    return new_x * side, new_z


def polygon_distance(x, z, polygon):
    nearest, inside = torch.full_like(x, torch.inf), True
    for (ax, az), (bx, bz) in zip(polygon, polygon[1:] + polygon[:1]):
        ex, ez, px, pz = bx - ax, bz - az, x - ax, z - az
        t = ((px * ex + pz * ez) / (ex * ex + ez * ez).clamp_min(1e-12)).clamp(0, 1)
        gap = (px - t * ex) ** 2 + (pz - t * ez) ** 2
        nearest = torch.minimum(nearest, gap)
        inside = (ex * pz - ez * px >= 0) & inside
    return (nearest + 1e-12).sqrt() * torch.where(inside, -1.0, 1.0)


def superfrustum(points, knobs):
    x, y, z = points.unbind(-1)
    x, z = unbent(x, z, knobs[..., 2], knobs[..., 6])
    return straight(x, y, z, knobs)


def straight(x, y, z, knobs):
    wide, deep, high, roundness, dilate, taper, _, hollow = knobs.unbind(-1)
    inner, half = torch.minimum(wide, deep) / 2, high / 2
    r = roundness * inner
    qx, qy = x.abs() - wide / 2 + r, y.abs() - deep / 2 + r
    flat = length(qx.clamp_min(0), qy.clamp_min(0)) + torch.maximum(qx, qy).clamp_max(0) - r
    top, closed = (taper - 1) * inner, no_hole(knobs)
    hole_top = torch.where(closed, -3 * inner, -inner + (top + inner) * hollow)
    hole_bottom = torch.where(closed, -3 * inner, -inner * (1 - hollow))
    return polygon_distance(flat, z, [(hole_top, half), (hole_bottom, -half), (torch.zeros_like(half), -half), (top, half)]) - dilate


def on(used):
    kept = used > 0.5
    return kept | ~kept.any(-1, keepdim=True)


# box: Shapes: kind + 8 knobs each (size, taper, round, bend)
@dataclass
class Shapes:
    knobs: torch.Tensor
    turns: torch.Tensor
    shifts: torch.Tensor
    used: torch.Tensor

    @classmethod
    def said(cls, raw):
        size = SIZE * (SIZE_RANGE * squashed(raw[..., :3] / SIZE_RANGE)).exp()
        roundness, dilate, taper, bend, hollow = raw[..., 3:KNOBS].unbind(-1)
        dilate, taper = share(dilate) * size.amin(-1) / 2, 2 * share(taper)
        most = torch.atan2(size[..., 2] / 2, half_width(size, dilate, taper)) / (torch.pi / 2)
        knobs = [share(roundness), dilate, taper, squashed(bend) * most, share(hollow)]
        return cls(torch.cat([size, torch.stack(knobs, -1)], -1), turn_from_6d(raw[..., 8:14]), raw[..., 14:17], raw[..., 17].sigmoid())

    def each(self, change):
        return Shapes(change(self.knobs), change(self.turns), change(self.shifts), change(self.used))

    def picked(self, slots):
        return self.each(lambda x: x[slots])

    def scaled(self, by):
        grows = torch.tensor([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool, device=self.knobs.device)
        return replace(self, knobs=torch.where(grows, self.knobs * by, self.knobs), shifts=self.shifts * by)

    @torch.no_grad()
    def some_surface(self, count):
        some = torch.multinomial(on(self.used).repeat_interleave(count, -1).float(), count)
        return self.surface(count)[0][torch.arange(len(some), device=some.device)[:, None], some]

    @torch.no_grad()
    def about(self, count):
        some = torch.multinomial(on(self.used).float(), count, replacement=True)
        each = torch.arange(len(some), device=some.device)[:, None]
        at = (torch.rand(*some.shape, 3, device=some.device) - 0.5) * self.knobs[each, some, :3]
        return torch.einsum("gpij,gpj->gpi", self.turns[each, some], at) + self.shifts[each, some]

    def distance(self, points):
        own = torch.einsum("gpsi,gsij->gpsj", points[:, :, None] - self.shifts[:, None], self.turns)
        return superfrustum(own, self.knobs[:, None])

    def surface(self, samples):
        knobs = self.knobs[:, :, None]
        with torch.no_grad():
            dilate, taper, hollow = self.knobs[..., 4], self.knobs[..., 5], knobs[..., 7]
            inner = self.knobs[..., :2].amin(-1)
            size = self.knobs[..., :3] + 2 * dilate[..., None]
            size[..., :2] += (taper - 1).clamp_min(0)[..., None] * inner[..., None]
            area = size.prod(-1, keepdim=True) / size
            face = torch.multinomial(area.flatten(0, 1), samples, replacement=True).view(*area.shape[:2], samples, 1)
            cube = torch.rand(*face.shape[:3], 3, device=size.device) * 2 - 1
            at = cube.scatter(-1, face, cube.gather(-1, face).sign()) * size[:, :, None] / 2
            in_hole = ~no_hole(knobs) & (torch.rand(at.shape[:-1], device=at.device) < hollow / (1 + hollow))
            hole = (knobs[..., :2] - ((1 - hollow) * inner[..., None])[..., None]) / size[:, :, None, :2]
            at[..., :2] *= torch.where(in_hole[..., None], hole, 1)
        for _ in range(5):
            at = at.detach().requires_grad_()
            with torch.enable_grad():
                off = straight(*at.unbind(-1), knobs)
                slope, = torch.autograd.grad(off.sum(), at, retain_graph=True)
            at = at.detach() - off[..., None] * slope / slope.square().sum(-1, keepdim=True).clamp_min(0.1)
        points = (bent(at, knobs) @ self.turns.transpose(-1, -2) + self.shifts[:, :, None]).flatten(1, 2)
        with torch.no_grad():
            slack = 1e-3 * self.knobs[:, None, :, :3].amax(-1)
            off = self.distance(points)
            own = torch.eye(self.used.shape[1], dtype=bool, device=at.device).repeat_interleave(samples, 0)
            landed = (~own | (off.abs() < slack)).all(-1)
        return points, landed

    @torch.no_grad()
    def pieces(self):
        points = self.surface(PIECE_SAMPLES)[0].unflatten(1, (-1, PIECE_SAMPLES)).cpu().double().numpy()
        return [[corners(p) for p, used in zip(slot, on) if used > 0.5] for slot, on in zip(points, self.used)]


@dataclass
class Pose:
    there: torch.Tensor | None
    turns: torch.Tensor
    shifts: torch.Tensor
    masks: torch.Tensor | None = None
    moves: torch.Tensor | None = None


@dataclass
class Said:
    there: torch.Tensor
    shapes: Shapes
    turns: torch.Tensor
    shifts: torch.Tensor
    early: tuple = ()
    masks: torch.Tensor | None = None
    moves: torch.Tensor | None = None

    def scaled(self, by):
        return replace(self, shapes=self.shapes.scaled(by), shifts=self.shifts * by, early=tuple(replace(e, shifts=e.shifts * by) for e in self.early))


# box: Read the notes around the reference point: 5 x 5 places, a patch apart
class LookAround(nn.Module):
    def __init__(self):
        super().__init__()
        self.where = nn.Linear(3, WIDTH)
        self.beside = nn.Parameter(torch.randn(AROUND_IT ** 2, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.read_notes = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        for start in (self.where.weight, self.where.bias, self.read_notes.out_proj.weight):
            nn.init.zeros_(start)

    def forward(self, slots, notes, points, shown=None):
        B, T, N, W = slots.shape
        slots = slots + self.where(points)
        steps = (torch.arange(AROUND_IT, device=slots.device) - AROUND_IT // 2) * 2 / PATCHES
        beside = torch.cartesian_prod(steps, steps).flip(-1)
        around = lambda x: F.grid_sample(x.float().view(B * T, PATCHES, PATCHES, -1).permute(0, 3, 1, 2), points[..., None, :2].flatten(0, 1) + beside, align_corners=False)
        # box: Hide patches: a hidden patch gives nothing here, its shown neighbours stand in, and with none the spot reads as outside the picture
        seen = around(notes) if shown is None else around(notes * shown[..., None]) * around(torch.ones_like(notes[..., :1])) / around(shown[..., None]).clamp_min(1e-6)
        seen = seen.permute(0, 2, 3, 1).flatten(0, 1) + self.beside
        x = self.norm(slots).view(B * T * N, 1, W)
        return slots + self.read_notes(x, seen, seen, need_weights=False)[0].view(B, T, N, W)


# box: Decoder layer, x 6 layers
class DecoderLayer(nn.Module):
    def __init__(self, whole_video):
        super().__init__()
        self.together = int(whole_video)
        self.see_each_other = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.read_notes = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True)
        self.feed_forward = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(3))

    def forward(self, slots, notes):
        B, T, N, W = slots.shape
        # box: Self-attention / slots see each other
        x = self.norms[0](slots).flatten(1, 2)
        slots = slots + self.see_each_other(x, x, x, need_weights=False)[0].unflatten(1, (T, N))
        # box: Cross-attention / slots read Pi4's notes, of their own frame or of the whole video
        together = self.together
        x, notes = self.norms[1](slots).flatten(together, together + 1), notes.flatten(together, together + 1)
        slots = slots + self.read_notes(x, notes, notes, need_weights=False)[0].reshape(B, T, N, W)
        # box: Feed-forward
        return slots + self.feed_forward(self.norms[2](slots))


def head(out):
    return nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, out))


def from_camera(places, camera):
    first, second, at = camera[:, :, None].split(3, -1)
    turn = torch.stack([first, second, torch.linalg.cross(first, second)], -1)
    return ((places - PI4_METRES * at)[..., None, :] @ turn)[..., 0, :]


# box: The reference point: where a slot's place lands in each frame's picture (1 at the edge) and how far, through Pi4's camera
def in_picture(shifts, camera):
    seen = from_camera(shifts, camera)
    pixel = 2 * LENS * seen[..., :2] / seen[..., 2:].clamp_min(0.5)
    return torch.cat([pixel.clamp(-3, 3), (seen.norm(dim=-1, keepdim=True).clamp_min(0.5) / METRES).log()], -1)


class LookBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.over_points, self.over_time = (nn.MultiheadAttention(WIDTH, HEADS, batch_first=True) for _ in range(2))
        self.feed_forward = nn.Sequential(nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in range(3))

    def forward(self, x):
        G, T, P, W = x.shape
        # box: Self-attention over the points of one frame
        y = self.norms[0](x).flatten(0, 1)
        x = x + self.over_points(y, y, y, need_weights=False)[0].view(G, T, P, W)
        # box: Self-attention over time, each point by itself
        y = self.norms[1](x).transpose(1, 2).flatten(0, 1)
        x = x + self.over_time(y, y, y, need_weights=False)[0].view(G, P, T, W).transpose(1, 2)
        # box: Feed-forward
        return x + self.feed_forward(self.norms[2](x))


# box: Read the notes where the slot's own surface lands, then correct its place + turn, x 3 looks
class LookAtSurface(nn.Module):
    def __init__(self):
        super().__init__()
        self.notes = nn.Sequential(nn.LayerNorm(NOTE), nn.Linear(NOTE, WIDTH))
        self.nothing_seen = nn.Parameter(torch.randn(WIDTH))
        self.where = nn.Linear(8, WIDTH)
        self.frame = nn.Parameter(torch.randn(FRAMES, 1, WIDTH))
        self.blocks = nn.ModuleList(LookBlock() for _ in range(LOOK_BLOCKS))
        self.correct = nn.Sequential(nn.LayerNorm(WIDTH), *head(9))
        nn.init.zeros_(self.correct[-1].weight)
        with torch.no_grad():
            self.correct[-1].bias.copy_(torch.tensor([1.0, 0, 0, 0, 1, 0, 0, 0, 0]))

    def tokens(self, notes, camera, clip, points, turns, shifts):
        ahead = torch.einsum("gtij,gpj->gtpi", turns, points)
        seen, centre = from_camera(ahead + shifts[:, :, None], camera), from_camera(shifts[:, :, None], camera)
        depth, size = seen[..., 2:].clamp_min(NEAREST), 2 * points.norm(dim=-1).amax(-1)[:, None, None, None]
        at = 2 * LENS * seen[..., :2] / depth
        front = -((seen - centre) * F.normalize(centre, dim=-1)).sum(-1, keepdim=True) / size
        inside = (at.abs() < 1).all(-1, keepdim=True) & (seen[..., 2:] > NEAREST)
        read = torch.cat([F.grid_sample(notes[b], at[clip == b].transpose(0, 1), padding_mode="border", align_corners=False).permute(2, 0, 3, 1) for b in clip.unique().tolist()])
        where = torch.cat([(points[:, None] / size).expand_as(ahead), at.clamp(-2, 2), depth.log(), front, inside.float()], -1)
        return torch.where(inside, read, self.nothing_seen) + self.where(where)

    def forward(self, notes, camera, slots, clip, points, turns, shifts):
        notes = self.notes(notes.float()).unflatten(2, (PATCHES, PATCHES)).permute(0, 1, 4, 2, 3)
        looks = []
        for _ in range(LOOKS):
            turns, shifts = turns.detach(), shifts.detach()
            x = torch.cat([slots[:, :, None], self.tokens(notes, camera[clip], clip, points, turns, shifts)], 2) + self.frame
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for block in self.blocks:
                    x = block(x)
            by = self.correct(x[:, :, 0].float())
            turns, shifts = turn_from_6d(by[..., :6]) @ turns, shifts + METRES * by[..., 6:]
            looks.append((turns, shifts))
        return looks


OPTIONS = ("whole_video", "mask_loss", "last_passes", "reference_point", "surface_points", "moves")
NOTES = {False: ("pi4motion384",), True: ("pi4late384", "pi4geometry384")}


class ShapeSlots(nn.Module):
    def __init__(self, options=()):
        super().__init__()
        self.options = options
        for name in options:
            self.register_buffer(f"with_{name}", torch.ones(1))
        # box: N slot queries
        self.queries = nn.Parameter(torch.randn(SLOTS, WIDTH))
        self.frame = nn.Parameter(torch.randn(FRAMES, 1, WIDTH))
        self.patch = nn.Parameter(torch.randn(PATCHES ** 2, WIDTH))
        self.notes = nn.Sequential(nn.LayerNorm(NOTE), nn.Linear(NOTE, WIDTH))
        self.camera = nn.Linear(9, WIDTH)
        self.layers = nn.ModuleList(DecoderLayer("whole_video" in options and i % 2 == 1) for i in range(LAYERS))
        self.norm = nn.LayerNorm(WIDTH)
        self.there, self.shapes, self.place = head(1), head(START.numel()), head(9)
        if "mask_loss" in options:
            self.mask_key = nn.Linear(WIDTH, WIDTH)
        if "last_passes" in options:
            self.last_passes = LastPasses()
        if "reference_point" in options:
            self.look_around = nn.ModuleList(LookAround() for _ in range(LAYERS - 1))
        if "surface_points" in options:
            self.look_at_surface = LookAtSurface()
        if "moves" in options:
            self.moves = head(1)
            nn.init.zeros_(self.moves[-1].weight)
            nn.init.constant_(self.moves[-1].bias, MOVES_AT_START)
        with torch.no_grad():
            self.shapes[-1].bias.copy_(START.flatten())
            self.place[-1].bias.copy_(torch.tensor([1.0, 0, 0, 0, 1, 0, 0, 0, 1]))

    def placed(self, slots):
        place = self.place(slots)
        if "moves" not in self.options:
            return place, None
        # box: Moves or not: a slot that does not move stays at its resting place and turn, the mean over its frames
        moves, rest = self.moves(slots.mean(-2))[..., 0], place.mean(-2, keepdim=True)
        return rest + (moves.sigmoid() if self.training else (moves > 0).float())[..., None, None] * (place - rest), moves

    def forward(self, notes, camera, shown=None):
        notes = self.last_passes(*notes) if "last_passes" in self.options else notes[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            read = (self.notes(notes) + self.patch + self.camera(camera)[:, :, None])
            if "whole_video" in self.options:
                read = read + self.frame
            slots = (self.queries + self.frame).expand(len(notes), -1, -1, -1)
            # box: Hide patches: the slots read only the shown half
            seen, after = read if shown is None else read[shown].view(*read.shape[:2], -1, WIDTH), []
            for i, layer in enumerate(self.layers):
                slots = layer(slots, seen)
                if "reference_point" in self.options and i > 0:
                    placed = METRES * self.placed(self.norm(after[-1]).transpose(1, 2))[0].transpose(1, 2)[..., 6:].detach().float()
                    slots = self.look_around[i - 1](slots, read, in_picture(placed, camera), shown)
                after.append(slots)
        slots = self.norm(torch.stack(after).float()).transpose(2, 3)
        whole = slots.mean(3)
        # box: Place + turn per frame, for the whole group
        place, moves = self.placed(slots)
        turns, shifts = turn_from_6d(place[..., :6]), METRES * place[..., 6:]
        # box: Mask, a training signal only: each slot's key against every patch note, a dot product
        masks = torch.einsum("lbntc,btpc->lbntp", self.mask_key(slots), read.float()) / WIDTH ** 0.5 if "mask_loss" in self.options else [[None] * len(notes)] * LAYERS
        moves = [[None] * len(notes)] * LAYERS if moves is None else moves
        # box: There or not
        there = self.there(whole)[..., 0]
        raw = self.shapes(whole[-1]).unflatten(-1, START.shape)
        each = [[Pose(there[l, b], turns[l, b], shifts[l, b], masks[l][b], moves[l][b]) for l in range(LAYERS)] for b in range(len(notes))]
        if "surface_points" in self.options and (there[-1] > 0).any():
            clip, slot = (there[-1] > 0).nonzero(as_tuple=True)
            surface = Shapes.said(raw[clip, slot].detach()).some_surface(LOOK_POINTS)
            for turned, placed in self.look_at_surface(notes, camera, slots[-1, clip, slot], clip, surface, turns[-1, clip, slot], shifts[-1, clip, slot]):
                turned, placed = turns[-1].index_put((clip, slot), turned), shifts[-1].index_put((clip, slot), placed)
                for b, said in enumerate(each):
                    said[-1:] = [Pose(None, said[-1].turns, said[-1].shifts), replace(said[-1], turns=turned[b], shifts=placed[b])]
        return [Said(last.there, Shapes.said(raw[b]), last.turns, last.shifts, tuple(early), last.masks, last.moves) for b, (*early, last) in enumerate(each)]


def options_of(kept):
    return [name for name in OPTIONS if f"with_{name}" in kept]


def kept_model(path):
    kept = torch.load(path)
    model = ShapeSlots(options_of(kept)).cuda()
    model.load_state_dict(kept)
    return model.eval()


# box: Pi4 camera head / where the camera is, every frame
def keep_cameras(names):
    missing = [n for n in names if not (MOVI / f"{n}.pi4camera384.npy").exists()]
    brain = Pi4Extended().cuda().eval() if missing else None
    for name in missing:
        seen = torch.from_numpy(np.load(MOVI / f"{name}.pi4enc384.npy")).cuda().float()
        positions = BLOCKS.patch_positions(FRAMES, PATCHES, PATCHES, seen.device)
        with torch.no_grad():
            poses = brain.camera(brain.geometry(seen, positions), positions).double()
        np.save(MOVI / f"{name}.pi4camera384.npy", (torch.linalg.inv(poses[0]) @ poses).float().cpu().numpy())


def camera_numbers(name, origin=0):
    poses = torch.from_numpy(np.load(MOVI / f"{name}.pi4camera384.npy"))
    poses = torch.linalg.inv(poses[origin]) @ poses
    return torch.cat([poses[:, :3, 0], poses[:, :3, 1], poses[:, :3, 3]], -1)


@cache
def asset_surface(asset):
    kept = np.load(SOLIDS / f"{asset}.npz")
    return trimesh.sample.sample_surface(trimesh.Trimesh(kept["vertices"], kept["faces"], process=False), SURFACE, seed=0)[0].astype(np.float32)


def true_solids(name):
    meshes = np.load(MOVI / f"{name}.meshes.npz")
    world = np.load(SCRATCH / "cache/movi_motion" / f"{name}.npz")["poses"][0, 0]
    floor_turn = meshes["turn"][0] @ world[:3, :3].T
    floor = trimesh.creation.cylinder(FLOOR_RADIUS, FLOOR_THICK)
    floor.vertices = (floor.vertices - [0, 0, FLOOR_THICK / 2]) @ floor_turn.T
    solids, surfaces = [], []
    for asset, scale, turn, surface in zip(meshes["asset"], meshes["scale"], meshes["turn"], np.load(MOVI / f"{name}.surface.npy")):
        kept = np.load(SOLIDS / f"{asset}.npz")
        solids.append(trimesh.Trimesh(kept["vertices"] * scale @ turn.T - surface.mean(0), kept["faces"], process=False))
        surfaces.append(asset_surface(asset) * scale @ turn.T - surface.mean(0))
    return solids + [floor], surfaces + [trimesh.sample.sample_surface(floor, SURFACE, seed=0)[0]], floor_turn, world


def raycast(mesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)), o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    return scene


# box: SuperFit's cuboids of each body, the largest where it has more than a slot can hold; the floor is one slab
def true_boxes(name, floor_turn):
    meshes = np.load(MOVI / f"{name}.meshes.npz")
    centres, turns, halves = [], [], []
    for asset, scale, turn, surface in zip(meshes["asset"], meshes["scale"], meshes["turn"], np.load(MOVI / f"{name}.surface.npy")):
        fit = np.load(CUBOIDS / f"{asset}.npz")
        large = np.argsort(-fit["box_half"].prod(-1))[:len(START)]
        centres.append(fit["box_centre"][large] * scale @ turn.T - surface.mean(0))
        turns.append(turn @ fit["box_turn"][large])
        halves.append(fit["box_half"][large] * scale)
    centres.append(np.array([[0, 0, -FLOOR_THICK / 2]]) @ floor_turn.T)
    turns.append(floor_turn[None])
    halves.append(np.array([[FLOOR_RADIUS, FLOOR_RADIUS, FLOOR_THICK / 2]]))
    boxes = dict(box_centres=np.zeros((len(centres), len(START), 3)), box_turns=np.tile(np.eye(3), (len(centres), len(START), 1, 1)), box_halves=np.ones((len(centres), len(START), 3)), box_real=np.zeros((len(centres), len(START))))
    for g, (centre, turn, half) in enumerate(zip(centres, turns, halves)):
        for kept, given in zip(boxes.values(), (centre, turn, half, 1)):
            kept[g, :len(centre)] = given
    return {k: torch.from_numpy(v).float() for k, v in boxes.items()}


def solid_or_air(name, solids, floor_turn):
    rng = np.random.default_rng(0)
    around = []
    for mesh, axes in zip(solids, [np.eye(3)] * (len(solids) - 1) + [floor_turn]):
        own = mesh.vertices @ axes
        low, high = own.min(0), own.max(0)
        margin = MARGIN * (high - low).max()
        around.append((rng.uniform(low - margin, high + margin, (AROUND, 3)) @ axes.T).astype(np.float32))
    kept = MOVI / f"{name}.inside{AROUND}.npy"
    if not kept.exists():
        half = kept.with_suffix(f".{os.uname().nodename}.{os.getpid()}.npy")
        np.save(half, np.packbits(np.stack([raycast(mesh).compute_occupancy(at, nthreads=1).numpy() > 0.5 for mesh, at in zip(solids, around)]), axis=-1))
        half.rename(kept)
    return dict(around=np.stack(around), inside=np.unpackbits(np.load(kept), axis=-1).astype(np.float32))


def true_groups(name, boxed, shaped):
    poses, middle = np.load(MOVI / f"{name}.poses.npy"), np.load(MOVI / f"{name}.surface.npy").mean(1)
    solids, surfaces, floor_turn, world = true_solids(name)
    truth = dict(points=np.stack(surfaces),
                 turns=np.concatenate([poses[..., :3, :3], np.tile(np.eye(3), (1, FRAMES, 1, 1))]),
                 shifts=np.concatenate([poses[..., :3, 3] + np.einsum("gtij,gj->gti", poses[..., :3, :3], middle),
                                        np.tile(poses[0, 0, :3, 3] - floor_turn @ world[:3, 3], (1, FRAMES, 1))]))
    truth |= solid_or_air(name, solids, floor_turn) if shaped else {}
    truth = {k: torch.from_numpy(v).float() for k, v in truth.items()}
    truth["labels96"] = torch.from_numpy(np.load(MOVI / f"{name}.labels384.npy")[:, ::LABELS // MASK, ::LABELS // MASK].copy())
    return truth | dict(size=2 * truth["points"].norm(dim=-1).amax(-1)) | (true_boxes(name, floor_turn) if boxed else {})


def true_tracks(name, truth):
    camera, solids = np.load(MOVI / f"{name}.camera.npz"), true_solids(name)[0]
    floor = len(solids) - 1
    group = np.concatenate([np.repeat(np.arange(floor), BODY_TRACKS), np.full(FLOOR_TRACKS, floor)])
    at = np.concatenate([truth["points"][:-1, :BODY_TRACKS].flatten(0, 1), truth["points"][-1, :FLOOR_TRACKS]])
    turns, shifts, to_cam = truth["turns"].numpy(), truth["shifts"].numpy(), camera["extrinsics"]
    world = np.einsum("ntij,nj->tni", turns[group], at) + shifts[group].swapaxes(0, 1)
    cam = tracking.transform(world, to_cam).astype(np.float32)
    pixels = cam @ camera["intrinsics"].swapaxes(1, 2)
    pixels = pixels[..., :2] / pixels[..., 2:]
    visible = (cam[..., 2] > 0) & (pixels >= 0).all(-1) & (pixels < camera["hw"][::-1]).all(-1)
    for t, eye in enumerate(np.linalg.inv(to_cam)[:, :3, 3]):
        scene = raycast(trimesh.util.concatenate([trimesh.Trimesh(m.vertices @ turns[g, t].T + shifts[g, t], m.faces, process=False) for g, m in enumerate(solids)]))
        visible[t] &= scene.cast_rays(np.concatenate([np.broadcast_to(eye, world[t].shape), world[t] - eye], -1).astype(np.float32))["t_hit"].numpy() > 0.9999
    asked = visible.any(0)
    return dict(world=torch.from_numpy(world[:, asked]).float(), tracks=Truth(cam[:, asked], visible[:, asked], to_cam, camera["intrinsics"][0], tuple(camera["hw"]), FPS, FRAMES, np.arange(asked.sum()), group[asked] + 1))


def true_outlines(name, bodies):
    camera, labels = np.load(MOVI / f"{name}.camera.npz"), np.load(MOVI / f"{name}.labels384.npy")
    rng, on_body, shown = np.random.default_rng(0), np.zeros((bodies, FRAMES, ON_BODY, 2), np.float32), np.zeros((bodies, FRAMES), np.float32)
    for g, t in np.ndindex(bodies, FRAMES):
        at = np.flatnonzero(labels[t] == g + 1)
        if len(at):
            some = rng.choice(at, ON_BODY)
            on_body[g, t], shown[g, t] = np.stack([some % LABELS, some // LABELS], -1) + 0.5, 1
    intrinsics = camera["intrinsics"].copy()
    intrinsics[:, :2] *= (LABELS / camera["hw"][::-1])[:, None]
    return dict(labels=torch.from_numpy(labels), on_body=torch.from_numpy(on_body), shown=torch.from_numpy(shown), to_cam=torch.from_numpy(camera["extrinsics"]).float(), intrinsics=torch.from_numpy(intrinsics).float())


def seen_from(truth, name, origin):
    to_cam = torch.from_numpy(np.load(MOVI / f"{name}.camera.npz")["extrinsics"][origin]).float()
    return truth | dict(turns=to_cam[:3, :3] @ truth["turns"], shifts=truth["shifts"] @ to_cam[:3, :3].T + to_cam[:3, 3])


# box: Training clips, read when their turn comes
@dataclass
class Clips(Dataset):
    names: list
    tracked: bool = False
    boxed: bool = False
    outlined: bool = False
    shaped: bool = True
    last_passes: bool = False
    any_origin: bool = False
    any_scale: bool = False

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        truth = true_groups(name, self.boxed, self.shaped)
        truth |= true_tracks(name, truth) if self.tracked else {}
        truth |= true_outlines(name, len(truth["points"]) - 1) if self.outlined else {}
        notes = [torch.from_numpy(np.load(MOVI / f"{name}.{kind}.npy")).flatten(1, -2) for kind in NOTES[self.last_passes]]
        origin = torch.randint(FRAMES, ()).item() if self.any_origin else 0
        camera = camera_numbers(name, origin)
        camera[:, 6:] *= ANY_SCALE ** (2 * torch.rand(()) - 1) if self.any_scale else 1
        return notes, camera, seen_from(truth, name, origin) if self.any_origin else truth


def on_disk(names, folders, last_passes=False):
    clips = [MOVI / f"{n}.{kind}" for n in names for kind in (*(f"{note}.npy" for note in NOTES[last_passes]), "poses.npy", "surface.npy", "meshes.npz", "camera.npz", "labels384.npy")]
    clips += [SCRATCH / "cache/movi_motion" / f"{n}.npz" for n in names]
    assets = {folder / f"{asset}.npz" for folder in folders for n in names if (MOVI / f"{n}.meshes.npz").exists() for asset in np.load(MOVI / f"{n}.meshes.npz")["asset"]}
    missing = [str(f) for f in (*clips, *sorted(assets)) if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing for {len(names)} clips: " + " ".join(missing[:20]))


def together(clips):
    notes, cameras, truths = zip(*clips)
    return [torch.stack(n) for n in zip(*notes)], torch.stack(cameras), truths


def to_gpu(truth):
    return {k: v.cuda() if torch.is_tensor(v) else v for k, v in truth.items()}


def on_gpu(notes, cameras, truths):
    return [n.cuda() for n in notes], cameras.cuda(), [to_gpu(t) for t in truths]


# box: Hide patches (training only): a random half of every frame's patches is shown
def random_half(clips):
    return torch.rand(clips, FRAMES, PATCHES ** 2, device="cuda").argsort(-1) < PATCHES ** 2 // 2


def meshes_freed_early(_):
    gc.freeze()
    gc.collect()


def shuffled_forever(count):
    return itertools.chain.from_iterable(torch.randperm(count).tolist() for _ in itertools.count())


def filled(off, owns):
    each = (owns[:, None] * (-off / SOFT).sigmoid()).clamp_max(0.9999)
    return 1 - (1 - each).log().sum(-1).exp()


def overlap_share(made, true):
    both = (made * true).sum(-1)
    return both / (made + true - made * true).sum(-1).clamp_min(1)


def ask(pool, groups, some, from_true):
    return torch.einsum("gtij,gtpj->gtpi", from_true, pool[groups[:, None, None], some]).flatten(1, 2)


# box: Shape loss: points on the true surface against its shapes, and points in and around it, solid or air
def shape_errors(shapes, turns, truth, groups, stride, count):
    from_true = turns[:, ::stride].transpose(-1, -2) @ truth["turns"][groups, ::stride]
    size, frames, device = truth["size"][groups][:, None, None], from_true.shape[1], turns.device
    some = torch.randint(SURFACE, (frames, count), device=device)
    off = shapes.distance(ask(truth["points"], groups, some, from_true)) / size
    # box: Each true point goes to its nearest shape
    owned = (-leaked(off) / SHARING).softmax(-1)
    share_owned = owned.mean(1)
    owns = (share_owned > OWNS_ENOUGH).float()
    surface = (owned.detach() * leaked(off)).sum(-1).mean(-1)
    some = torch.randint(AROUND, (frames, count), device=device)
    off = shapes.distance(ask(truth["around"], groups, some, from_true)) / size
    inside = truth["inside"][groups[:, None, None], some].flatten(1)
    crowd = (owns[:, None] * (-(off + CLOSE) / SOFT).sigmoid()).sum(-1)
    return dict(surface=surface,
                inside=-(overlap_share(filled(off, owns), inside) + 1e-6).log(),
                overlap=(crowd - 1).clamp_min(0).mean(-1),
                # box: Used or not: does it own enough of the points
                used=F.binary_cross_entropy(shapes.used, owns, reduction="none").mean(-1),
                # box: Fewer shapes: a small cost per shape's share of the points
                fewer=(share_owned + 0.01).sqrt().mean(-1).square())


# box: Copy loss (stage 1 only): a shape against a cuboid, by their corners and by their knobs
def copy_errors(shapes, centres, axes, halves, size):
    wide = shapes.knobs[..., :3]
    ours = shapes.turns * wide[..., None, :] / 2
    corners = ((shapes.shifts[..., None, :] - centres).square().sum(-1) + (ours[..., None, :, :] - axes).square().sum((-1, -2)) + 1e-12).sqrt()
    roundness, dilate, taper, bend, hollow = shapes.knobs[..., 3:].unbind(-1)
    plain = torch.stack([roundness, dilate / wide.amin(-1), taper - 1, bend, hollow], -1).abs()
    return corners.mean(-1) / size, (wide / 2 / halves).log().abs().sum(-1) + plain.sum(-1)


# box: Match inside a slot (Hungarian): each shape to one cuboid or to nothing, the cuboid named any of its 24 ways round
@torch.no_grad()
def match_boxes(shapes, centres, axes, halves, real, size):
    ways = SAME_BOX.to(size)
    corners, knobs = copy_errors(shapes.each(lambda x: x[:, :, None, None]), centres[:, None, :, None, ::MATCH_STRIDE], (axes[:, :, None, ::MATCH_STRIDE] @ ways[:, None])[:, None], torch.einsum("gki,wij->gkwj", halves, ways.abs())[:, None], size[:, None, None, None])
    cost, way = (COPY_WEIGHTS["box"] * corners + COPY_WEIGHTS["knobs"] * knobs).min(-1)
    cost = (cost - COPY_WEIGHTS["used"] * shapes.used[:, :, None]) * real[:, None]
    shape = torch.from_numpy(np.stack([linear_sum_assignment(c.T)[1] for c in cost.cpu().numpy()])).to(way)
    return shape, ways[way.gather(1, shape[:, None])[:, 0]]


def copy_losses(shapes, turns, truth, groups):
    from_true = (turns.transpose(-1, -2) @ truth["turns"][groups])[:, None]
    centres, box_turns, halves, real = (truth[f"box_{k}"][groups] for k in ("centres", "turns", "halves", "real"))
    centres, axes, size = (from_true @ centres[:, :, None, :, None])[..., 0], from_true @ (box_turns * halves[:, :, None])[:, :, None], truth["size"][groups]
    shape, ways = match_boxes(shapes, centres, axes, halves, real, size)
    paired = shapes.each(lambda x: x[torch.arange(len(x), device=x.device)[:, None], shape])
    corners, knobs = copy_errors(paired, centres, axes @ ways[:, :, None], (halves[:, :, None] @ ways.abs())[:, :, 0], size[:, None])
    return dict(box=(corners * real).sum(-1) / real.sum(-1), knobs=(knobs * real).sum(-1) / real.sum(-1), used=F.binary_cross_entropy(paired.used, real, reduction="none").mean(-1))


def leaked(off):
    return torch.where(off > 0, off, -WITHIN * off)


@torch.no_grad()
def iou(shapes, turns, truth, groups):
    from_true = turns.transpose(-1, -2) @ truth["turns"][groups]
    some = torch.randint(AROUND, (from_true.shape[1], SCORE_POINTS), device=turns.device)
    made = ((shapes.distance(ask(truth["around"], groups, some, from_true)) < 0) & (shapes.used[:, None] > 0.5)).any(-1).float()
    return overlap_share(made, truth["inside"][groups[:, None, None], some].flatten(1))


# box: Place loss: its centre against the true centre
def place_error(shifts, true_shifts):
    return (shifts - true_shifts).norm(dim=-1).mean(-1)


# box: The true mask of every group: its label, the floor's is everything that is no body
def true_masks(truth, groups):
    return truth["labels96"] == ((groups + 1) % len(truth["points"]))[:, None, None, None]


def patch_masks(truth):
    every = torch.arange(len(truth["points"]), device=truth["labels96"].device)
    return F.avg_pool2d(true_masks(truth, every).float(), MASK // PATCHES).flatten(2)


# box: Mask loss: cross-entropy and Dice, over the whole clip (training only)
def mask_errors(logits, truth, groups):
    wanted = patch_masks(truth)[groups]
    if "shown" in truth:
        logits, wanted = (x[:, truth["shown"]][:, None] for x in (logits, wanted))
    made = logits.sigmoid()
    dice = 1 - (2 * (made * wanted).sum((-1, -2)) + 1) / (made.sum((-1, -2)) + wanted.sum((-1, -2)) + 1)
    return F.binary_cross_entropy_with_logits(logits, wanted, reduction="none").mean((-1, -2)) + dice


# box: Match (Hungarian): each slot to one true group of glued shapes
@torch.no_grad()
def match(said, truth, shaped=True):
    slots, groups = len(said.there), len(truth["points"])
    a, g = (i.flatten() for i in torch.meshgrid(torch.arange(slots, device="cuda"), torch.arange(groups, device="cuda"), indexing="ij"))
    shape = shape_errors(said.shapes.picked(a), said.turns[a], truth, g, MATCH_STRIDE, MATCH_POINTS) if shaped else {}
    mask = MASK_WEIGHT * mask_errors(said.masks[a], truth, g) if said.masks is not None else 0
    cost = sum(SHAPE_WEIGHTS[k] * v for k, v in shape.items()) + mask + WEIGHTS["place"] * place_error(said.shifts[a], truth["shifts"][g]) - WEIGHTS["there"] * said.there[a].sigmoid()
    rows, columns = linear_sum_assignment(cost.view(slots, groups).cpu())
    return torch.from_numpy(rows).cuda(), torch.from_numpy(columns).cuda()


# box: Turn-change loss (training only)
def turned_since_start(turns):
    return turns @ turns[:, :1].transpose(-1, -2)


def turning_error(turns, true_turns):
    return turning_error_between(turned_since_start(turns), turned_since_start(true_turns))


def turning_error_between(turned, truly_turned):
    off = turned.transpose(-1, -2) @ truly_turned
    twist = (off - off.transpose(-1, -2)) / 2
    sin = (twist.square().sum((-1, -2)) / 2 + 1e-12).sqrt()
    cos = (off.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.atan2(sin, cos)


def turning_error_squared(turns, true_turns):
    return (turned_since_start(turns) - turned_since_start(true_turns)).square().sum((-1, -2)) / 2


# box: Turn-change loss over all pairs of frames in which the body is seen (training only): the mean over pairs of the squared matrix difference / 2, which is 3 less the squared size of the mean difference
def turning_error_pairs(turns, true_turns, seen):
    off = turns.transpose(-1, -2) @ true_turns
    mean = (off * seen[..., None, None]).sum(1) / seen.sum(1).clamp_min(1)[:, None, None]
    return (3 - mean.square().sum((-1, -2))) * seen.any(1)


# box: One scale per clip (training only): the least-squares factor from our places to the true ones
def aligned(said, truth, shaped=True):
    seen = said.there.detach().sigmoid()
    by = truth["shifts"].norm(dim=-1).mean() / ((said.shifts.detach().norm(dim=-1).mean(-1) * seen).sum() / seen.sum())
    for _ in range(2):
        slots, groups = match(said.scaled(by.clamp(*SCALES)), truth, shaped)
        ours, true = said.shifts[slots], truth["shifts"][groups]
        by = (ours * true).sum() / ours.square().sum()
    return said.scaled(by.clamp(*SCALES)), slots, groups


@torch.no_grad()
def median_scale(said, truth, shaped):
    _, slots, groups = aligned(said, truth, shaped)
    return truth["shifts"][groups].norm(dim=-1).median() / said.shifts[slots].norm(dim=-1).median()


def nearest_along(shapes, eyes, rays):
    off = lambda depth: (shapes.distance(eyes + depth[..., None] * rays) + AWAY * ~on(shapes.used)[:, None]).amin(-1)
    with torch.no_grad():
        depth, reach = -(eyes * rays).sum(-1), shapes.about(ABOUT).norm(dim=-1).amax(-1)[:, None]
        for _ in range(2):
            tried = torch.stack([(depth + step * reach).clamp_min(0) for step in torch.linspace(-1, 1, ALONG).tolist()], -1)
            depth = tried.gather(-1, torch.stack([off(d) for d in tried.unbind(-1)], -1).argmin(-1, keepdim=True))[..., 0]
            reach = 2 * reach / (ALONG - 1)
    return off(depth)


# box: Outline loss (training only): rays through its true mask must hit our shape, rays of ours that land on the background must not
def outline_errors(mine, truth, groups):
    kept = (groups < len(truth["points"]) - 1).nonzero()[:, 0]
    bodies, shapes, frames = groups[kept], mine.shapes.picked(kept), torch.randperm(FRAMES, device=groups.device)[:OUTLINE_FRAMES]
    turns, shifts = mine.turns[kept][:, frames], mine.shifts[kept][:, frames]
    to_cam, intrinsics = truth["to_cam"][frames], truth["intrinsics"][frames]
    eyes = -torch.einsum("tji,tj->ti", to_cam[:, :3, :3], to_cam[:, :3, 3])
    with torch.no_grad():
        some = torch.randint(ON_BODY, (*shifts.shape[:2], RAYS), device=groups.device)
        pixels = truth["on_body"][bodies[:, None, None], frames[:, None], some]
        through = torch.einsum("tij,gtrj->gtri", torch.linalg.inv(intrinsics @ to_cam[:, :3, :3]), F.pad(pixels, (0, 1), value=1.0))
        ours = torch.einsum("gtij,gtrj->gtri", turns, shapes.about(OUTLINE_FRAMES * RAYS).unflatten(1, (OUTLINE_FRAMES, RAYS))) + shifts[:, :, None]
        seen = torch.einsum("tij,gtrj->gtri", intrinsics @ to_cam[:, :3, :3], ours - eyes[:, None])
        column, row = (seen[..., :2] / seen[..., 2:]).floor().unbind(-1)
        inside = (seen[..., 2] > 0) & (column >= 0) & (row >= 0) & (column < LABELS) & (row < LABELS)
        air = inside & (truth["labels"][frames[:, None], (row * inside).long(), (column * inside).long()] == 0)
        rays = F.normalize(torch.cat([through, ours - eyes[:, None]], 2), dim=-1)
    own_eyes = torch.einsum("gtji,gtj->gti", turns, eyes - shifts)[:, :, None].expand_as(rays)
    off = nearest_along(shapes, own_eyes.flatten(1, 2), (rays @ turns).flatten(1, 2)).unflatten(1, rays.shape[1:3]) / truth["size"][bodies][:, None, None]
    shown = truth["shown"][bodies][:, frames]
    return dict(cover=(off[..., :RAYS].clamp_min(0).mean(-1) * shown).sum() / shown.sum().clamp_min(1), stay=((-off[..., RAYS:]).clamp_min(0) * air).mean())


def moved_since(shifts, first):
    return shifts - shifts[torch.arange(len(first), device=first.device), first][:, None]


def moves_over(shifts, metres):
    return (shifts - shifts[:, :1]).norm(dim=-1).amax(-1) > metres


# box: Moved-points loss (training only): points on the true body where it is first seen, carried by our motion since then, against where they truly go
def moved_errors(turns, shifts, truth, groups):
    bodies = groups < len(truth["points"]) - 1
    groups, turns, shifts, true_turns, true_shifts = groups[bodies], turns[bodies], shifts[bodies], truth["turns"][groups[bodies]], truth["shifts"][groups[bodies]]
    first, each = true_masks(truth, groups).any(-1).any(-1).float().argmax(-1), torch.arange(len(groups), device=groups.device)
    some = torch.randint(SURFACE, (MOVED_POINTS,), device=groups.device)
    own = torch.einsum("gij,gpj->gpi", true_turns[each, first], truth["points"][groups][:, some])
    since = lambda t: t @ t[each, first][:, None].transpose(-1, -2)
    off = torch.einsum("gtij,gpj->gtpi", since(turns) - since(true_turns), own) + (moved_since(shifts, first) - moved_since(true_shifts, first))[:, :, None]
    return (off.square().sum(-1) + 1e-12).sqrt().mean()


# box: Truly moves or not: over 10 cm from its place at frame 0, or 2 degrees
def truly_moves(truth, groups):
    shifts, turns = truth["shifts"][groups], truth["turns"][groups]
    return moves_over(shifts, MOVES_BY) | (turning_error(torch.eye(3, device=turns.device).expand_as(turns), turns).rad2deg().amax(-1) > MOVES)


def pose_errors(pose, truth, slots, groups, squared_turning=False, moved_points=False, turning_pairs=False):
    there = dict(there=F.binary_cross_entropy_with_logits(pose.there, torch.zeros_like(pose.there).index_fill(0, slots, 1))) if pose.there is not None else {}
    mask = dict(mask=mask_errors(pose.masks[slots], truth, groups).mean()) if pose.masks is not None else {}
    moved = dict(moved=moved_errors(pose.turns[slots], pose.shifts[slots], truth, groups)) if moved_points else {}
    moves = dict(moves=F.binary_cross_entropy_with_logits(pose.moves[slots], truly_moves(truth, groups).float())) if pose.moves is not None else {}
    turns = pose.turns[slots], truth["turns"][groups]
    turning = turning_error_pairs(*turns, true_masks(truth, groups).any(-1).any(-1)) if turning_pairs else (turning_error_squared if squared_turning else turning_error)(*turns)
    return mask | there | moved | moves | dict(place=place_error(pose.shifts[slots], truth["shifts"][groups]).mean(), turning=turning.mean())


# box: Losses (training only)
def losses(said, truth, copy=False, scale_free=False, outline=False, shaped=True, squared_turning=False, moved_points=False, turning_pairs=False):
    said, slots, groups = aligned(said, truth, shaped) if scale_free else (said, *match(said, truth, shaped))
    mine = Said(said.there[slots], said.shapes.picked(slots), said.turns[slots], said.shifts[slots], masks=said.masks if said.masks is None else said.masks[slots], moves=said.moves if said.moves is None else said.moves[slots])
    shape = {} if not shaped else copy_losses(mine.shapes, mine.turns, truth, groups) if copy else shape_errors(mine.shapes, mine.turns, truth, groups, 1, FRAME_POINTS)
    outlines = outline_errors(mine, truth, groups) if outline else {}
    pose = pose_errors(said, truth, slots, groups, squared_turning, moved_points, turning_pairs)
    # box: The same place, turning, there and mask losses after every earlier decoder layer, on the last layer's match (training only)
    early = [pose_errors(e, truth, slots, groups, squared_turning, moved_points, turning_pairs) for e in said.early]
    return pose | {f"early_{k}": sum(e[k] for e in early if k in e) for k in pose if early} | {k: v.mean() for k, v in shape.items()} | outlines, mine, groups


# box: Tracking APD: each point rides on our nearest used shape at the frame it is first seen (with no shapes learned, on the slot matched to its own body)
@torch.no_grad()
def apd(said, truth, rides_on=None):
    world, true = truth["world"], truth["tracks"]
    points = torch.arange(world.shape[1], device="cuda")
    start = torch.from_numpy(true.visible.argmax(0)).cuda()
    at = world[start, points]
    own = torch.einsum("snji,snj->sni", said.turns[:, start], at - said.shifts[:, start])
    if rides_on is None:
        away = said.shapes.distance(own).abs() + AWAY * ((said.shapes.used <= 0.5) | (said.there <= 0)[:, None])[:, None]
        slot = away.amin(-1).argmin(0)
    else:
        slot = rides_on[torch.from_numpy(true.segment - 1).cuda()]
    ours = (torch.einsum("ntij,nj->tni", said.turns[slot], own[slot, points]) + said.shifts[slot].transpose(0, 1)).cpu().numpy()
    floor = true.segment == len(truth["points"])
    still = at.expand_as(world).cpu().numpy()
    far = np.append(moves_over(truth["shifts"], MOVES_FAR).cpu().numpy(), True)[np.where(floor, -1, true.segment - 1)]
    bodies, ground, bodies_still, bodies_far = (tracking.score(moved[:, some], true.visible[:, some], true.world_to_cam, replace(true, tracks=true.tracks[:, some], visible=true.visible[:, some], points=np.arange(some.sum()), segment=true.segment[some]), "true", False) for moved, some in ((ours, ~floor), (ours, floor), (still, ~floor), (ours, far)))
    return {f"apd_{k}": torch.tensor(v) for k, v in dict(static=bodies["static"], moving_seen=bodies["moving_seen"], moving_seen_if_still=bodies_still["moving_seen"], far_moving_seen=bodies_far["moving_seen"], moving_hidden=bodies["moving_hidden"], moving_hidden_if_still=bodies_still["moving_hidden"], floor=ground["static"]).items()}


# box: Place, split into the direction and the distance from the camera, over the frames where a body is seen; raw, and after one scale per clip
def sight_scores(mine, truth, groups):
    bodies = groups < len(truth["points"]) - 1
    ours, true = mine.shifts[bodies], truth["shifts"][groups[bodies]]
    seen = true_masks(truth, groups[bodies]).any(-1).any(-1)
    eyes = torch.from_numpy(np.linalg.inv(truth["tracks"].world_to_cam)[:, :3, 3]).to(ours)
    away = (true - eyes).norm(dim=-1)[seen]
    by = (true.norm(dim=-1) / ours.norm(dim=-1))[seen].median()
    off = lambda scale: 100 * ((scale * ours - eyes).norm(dim=-1)[seen] / away - 1).abs().mean()
    angle = torch.atan2(torch.linalg.cross(ours - eyes, true - eyes).norm(dim=-1), ((ours - eyes) * (true - eyes)).sum(-1)).rad2deg()
    return dict(body_place_cm=100 * place_error(ours, true).mean(), body_place_no_video_cm=no_video_place(truth), body_place_scaled_cm=100 * place_error(by * ours, true).mean(), clip_scale=by, direction=angle[seen].mean(), distance=off(1), distance_scaled=off(by))


# box: No-video place: what the same fixed paths for every clip score on place, matched to its groups: the score without any video
def no_video_place(truth):
    off = (torch.from_numpy(np.load(FIXED_PATHS)).to(truth["shifts"])[:, None] - truth["shifts"]).norm(dim=-1).mean(-1)
    path, group = linear_sum_assignment(off.cpu())
    return 100 * off[path, group][group < len(truth["points"]) - 1].mean()


def above_floor(truth):
    slab, start, bodies = truth["points"][-1], truth["shifts"][-1, 0], truth["points"][:-1]
    up = torch.linalg.svd(slab - slab.mean(0), full_matrices=False).Vh[2]
    up = -up * (slab.mean(0) @ up).sign()
    return torch.einsum("i,gtij,gpj->gtp", up, truth["turns"][:-1], bodies).amin(-1) + (truth["shifts"][:-1] - start) @ up


# box: Place since a body is first seen, against how far it truly moved since, over the later frames where a moving body is seen
def moved_scores(mine, truth, groups):
    bodies = groups < len(truth["points"]) - 1
    seen = true_masks(truth, groups[bodies]).any(-1).any(-1)
    first, ours, true = seen.float().argmax(-1), mine.shifts[bodies], truth["shifts"][groups[bodies]]
    eyes = torch.from_numpy(np.linalg.inv(truth["tracks"].world_to_cam)[:, :3, 3]).to(ours)
    truly, off = moved_since(true, first), moved_since(ours, first) - moved_since(true, first)
    later = seen & (torch.arange(FRAMES, device=first.device) > first[:, None])
    moves = truly.norm(dim=-1).amax(-1, keepdim=True) > MOVES_BY
    kept, still = later & moves, later & ~moves
    far = later & moves_over(true, MOVES_FAR)[:, None]
    along = (off * F.normalize(true - eyes, dim=-1)).sum(-1).abs()
    distance_off = ((ours - eyes).norm(dim=-1) - (true - eyes).norm(dim=-1)).abs()
    in_air = above_floor(truth)[groups[bodies]] > IN_AIR
    from_air = in_air.gather(1, first[:, None])
    split = {}
    for where, starts, now in (("air", from_air, in_air), ("floor", ~from_air, ~in_air)):
        split |= {f"{where}_moved_pairs": (kept & starts).sum().float(), f"{where}_moved_off_along_cm": 100 * along[kept & starts].sum(), f"{where}_frames": (seen & now).sum().float(), f"{where}_distance_cm": 100 * distance_off[seen & now].sum()}
    return split | dict(moved_pairs=kept.sum().float(), moved_off_cm=100 * off.norm(dim=-1)[kept].sum(), moved_off_along_cm=100 * along[kept].sum(), moved_truly_cm=100 * truly.norm(dim=-1)[kept].sum(), far_moved_pairs=far.sum().float(), far_moved_off_cm=100 * off.norm(dim=-1)[far].sum(), far_moved_truly_cm=100 * truly.norm(dim=-1)[far].sum(), still_pairs=still.sum().float(), still_off_cm=100 * off.norm(dim=-1)[still].sum())


# box: Turning of the bodies that move far, since first seen and frame to frame, beside held still; summed, so that clips pool
def far_movers_turns(mine, truth, groups):
    bodies = groups < len(truth["points"]) - 1
    far = moves_over(truth["shifts"][groups[bodies]], MOVES_FAR)
    ours, true = mine.turns[bodies][far], truth["turns"][groups[bodies]][far]
    seen = true_masks(truth, groups[bodies][far]).any(-1).any(-1)
    first = seen.float().argmax(-1)
    later = seen & (torch.arange(FRAMES, device=first.device) > first[:, None])
    since = lambda t: t @ t[torch.arange(len(first), device=first.device), first][:, None].transpose(-1, -2)
    step = lambda t: t[:, 1:] @ t[:, :-1].transpose(-1, -2)
    made = {}
    for name, change, kept in (("since_seen", since, later), ("step", step, seen[:, 1:] & seen[:, :-1])):
        we, truly = change(ours), change(true)
        off = lambda turns: turning_error_between(turns, truly)[kept].sum().rad2deg()
        made |= {f"far_movers_{name}_pairs": kept.sum().float(), f"far_movers_{name}_turning": off(we), f"far_movers_{name}_still": off(torch.eye(3, device=ours.device).expand_as(truly))}
    return made


# box: The moves-or-not switch: true movers it holds, and still bodies it holds; counted, so that clips pool
def switch_scores(mine, truth, groups):
    bodies = groups < len(truth["points"]) - 1
    let, truly = mine.moves[bodies] > 0, truly_moves(truth, groups[bodies])
    far = moves_over(truth["shifts"][groups[bodies]], MOVES_FAR)
    return dict(far_movers=far.sum().float(), far_movers_held=(far & ~let).sum().float(), movers=truly.sum().float(), movers_held=(truly & ~let).sum().float(), stills=(~truly).sum().float(), stills_held=(~truly & ~let).sum().float())


# box: Turning since frame 0, over the pairs of frames (0, t) that turn far, a body well seen in both; summed, so that clips pool
def far_turns(mine, truth, groups):
    bodies = groups < len(truth["points"]) - 1
    ours, true = mine.turns[bodies], truth["turns"][groups[bodies]]
    seen = true_masks(truth, groups[bodies]).sum((-1, -2)) >= FAR_CELLS
    since, true_since = ours @ ours[:, :1].transpose(-1, -2), true @ true[:, :1].transpose(-1, -2)
    still = turning_error(torch.eye(3, device="cuda").expand_as(true_since), true_since).rad2deg()
    far = seen & seen[:, :1] & (still > FAR)
    return dict(far_pairs=far.sum().float(), far_turning=turning_error(since, true_since)[far].sum().rad2deg(), far_never_turning=still[far].sum())


# box: Mask IoU over the whole clip in 24 x 24 patches, of every body that fills a patch
def mask_iou(mine, truth, groups):
    wanted, made = (patch_masks(truth)[groups] > 0.5).flatten(1), (mine.masks > 0).flatten(1)
    seen = wanted.any(-1) & (groups < len(truth["points"]) - 1)
    return ((wanted & made).sum(-1) / (wanted | made).sum(-1))[seen].mean()


def solid_scores(shapes, turns, truth, groups, floor):
    each = iou(shapes, turns, truth, groups)
    return dict(iou=each[~floor].mean(), floor_iou=each[floor].mean(), used=(shapes.used > 0.5).sum(-1).float().mean())


@torch.no_grad()
def score(said, truth, scale_free=False, shaped=True):
    scale = median_scale(said, truth, shaped) if scale_free else torch.tensor(1.0)
    said = said.scaled(scale) if scale_free else said
    made, mine, groups = losses(said, truth, shaped=shaped)
    true_turns = truth["turns"][groups]
    never_turning = turning_error(torch.eye(3, device="cuda").expand_as(true_turns), true_turns).rad2deg()
    moving = never_turning.amax(-1) > MOVES
    solid = dict(surface=made["surface"]) | solid_scores(mine.shapes, mine.turns, truth, groups, groups == len(truth["points"]) - 1) if shaped else {}
    in_order = replace(mine, shifts=mine.shifts[groups.argsort()], turns=mine.turns[groups.argsort()])
    tracked = apd(said, truth) if shaped else apd(in_order, truth, torch.arange(len(groups), device="cuda"))
    return dict(place=made["place"], scale=scale) | (switch_scores(mine, truth, groups) if mine.moves is not None else {}) | sight_scores(mine, truth, groups) | far_turns(mine, truth, groups) | moved_scores(mine, truth, groups) | far_movers_turns(mine, truth, groups) | (dict(mask_iou=mask_iou(mine, truth, groups)) if mine.masks is not None else {}) | solid | dict(turning=turning_error(mine.turns, true_turns)[moving].mean().rad2deg(), never_turning=never_turning[moving].mean(), moving=moving.sum().float(), there=(said.there > 0).sum().float(), groups=torch.tensor(float(len(groups)))) | tracked


# box: Scene list (code) loads into MuJoCo
@torch.no_grad()
def into_mujoco(said, frame):
    there = (said.there > 0).nonzero()[:, 0]
    pieces = said.shapes.picked(there).pieces()
    paths = np.tile(np.eye(4), (len(there), 1, 1))
    paths[:, :3, :3], paths[:, :3, 3] = said.turns[there, frame].cpu(), said.shifts[there, frame].cpu()
    bodies = [(p, path[None]) for p, path in zip(pieces, paths) if p]
    ground, path = bodies.pop(np.argmax([np.ptp(np.concatenate(p), 0).max() for p, _ in bodies]))
    ground = np.concatenate(ground) @ path[0, :3, :3].T + path[0, :3, 3]
    up = np.linalg.svd(ground - ground.mean(0))[2][2]
    up *= -np.sign(ground.mean(0) @ up)
    return built(bodies, up, (ground @ up).max(), [])


@dataclass
class TrueShapes:
    scenes: list
    used: torch.Tensor
    points: torch.Tensor
    scale: float = 1.0

    def picked(self, slots):
        return replace(self, scenes=[self.scenes[i] for i in slots], used=self.used[slots], points=self.points[slots])

    def scaled(self, by):
        return replace(self, scale=self.scale * float(by))

    def about(self, count):
        return self.scale * self.points[:, torch.randint(self.points.shape[1], (count,))]

    def distance(self, points):
        return self.scale * torch.stack([torch.from_numpy(s.compute_signed_distance((p / self.scale).detach().cpu().numpy()).numpy()) for s, p in zip(self.scenes, points)]).to(points)[..., None]


def zero_check(name, scale_free, outline):
    truth, solids = to_gpu(Clips([name], tracked=True, outlined=outline)[0][2]), true_solids(name)[0]
    any_axes = turn_from_6d(torch.randn(len(solids), 6, device="cuda"))
    for mesh, axes in zip(solids, any_axes.cpu().numpy()):
        mesh.vertices = mesh.vertices @ axes
    order = torch.randperm(len(solids), device="cuda")
    shapes = TrueShapes([raycast(m) for m in solids], torch.ones(len(solids), 1, device="cuda"), truth["points"] @ any_axes)
    said = Said(torch.full((len(solids),), 20.0, device="cuda"), shapes.picked(order), (truth["turns"] @ any_axes[:, None])[order], truth["shifts"][order]).scaled(ZERO_SCALE if scale_free else 1.0)
    made, _, groups = losses(said, truth, scale_free=scale_free, outline=outline)
    print(f"zero check {name}: {len(order)} groups, all matched to themselves: {torch.equal(groups, order)}; " + printed(made | score(said, truth, scale_free)))


@torch.no_grad()
def copy_check(name):
    truth = to_gpu(Clips([name], tracked=True, boxed=True)[0][2])
    centres, turns, halves, real = (truth[f"box_{k}"] for k in ("centres", "turns", "halves", "real"))
    groups, shapes = real.shape
    any_axes, order = turn_from_6d(torch.randn(groups, 6, device="cuda")), torch.randperm(shapes, device="cuda")
    ways = SAME_BOX.cuda()[torch.randint(len(SAME_BOX), (groups, shapes), device="cuda")]
    knobs = torch.cat([2 * (halves[:, :, None] @ ways.abs())[:, :, 0], torch.tensor([0.0, 0, 1, 0, 0], device="cuda").expand(groups, shapes, 5)], -1)
    said = Said(torch.full((groups,), 20.0, device="cuda"), Shapes(knobs, any_axes.transpose(-1, -2)[:, None] @ turns @ ways, centres @ any_axes, real).each(lambda x: x[:, order]), truth["turns"] @ any_axes[:, None], truth["shifts"])
    made, _, matched = losses(said, truth, copy=True)
    print(f"copy check {name}: SuperFit's cuboids said back, all matched to themselves: {torch.equal(matched, torch.arange(groups, device='cuda'))}; {printed(made)}; what they score, the most stage 1 can reach: {printed(score(said, truth))}", flush=True)


@torch.no_grad()
def distance_check():
    short, long, landed = [], [], []
    for _ in range(CHECK_ROUNDS):
        raw = START[:1].cuda() + CHECK_SPREAD * torch.randn(CHECK_SHAPES, 1, START.shape[1], device="cuda")
        raw[0, 0, :KNOBS] = torch.tensor([4.7, 2.0, -7.0, 0, -3, 0, 30, -30])
        shapes = replace(Shapes.said(raw), used=torch.ones(CHECK_SHAPES, 1, device="cuda"))
        made, shown = shapes.surface(CHECK_SAMPLES)
        made = torch.where(shown[..., None] > 0, made, made[torch.arange(CHECK_SHAPES), shown.float().argmax(-1)][:, None])
        reach = (made - shapes.shifts).norm(dim=-1).amax(-1)
        asked = shapes.shifts + (2.5 * torch.rand(CHECK_SHAPES, CHECK_POINTS, 3, device="cuda") - 1.25) * reach[:, None, None]
        off = shapes.distance(asked)[..., 0].abs() - torch.cdist(asked, made).amin(-1)
        short.append((-off / reach[:, None]).amax(-1))
        long.append((off / reach[:, None]).amax(-1))
        landed.append((shown > 0).float().mean(-1))
    short, long, landed = torch.cat(short), torch.cat(long), torch.cat(landed)
    print(f"distance check: {len(short)} extreme shapes against the nearest of their own surface, in shares of their reach: too near by at most {short.max():.3f} (half by {short.median():.3f}), too far by at most {long.max():.3f} (half by {long.median():.3f}); samples landed at least {landed.min():.2f}", flush=True)
    assert short.max() < CHECK_WORST


def printed(numbers):
    return " ".join(f"{k} {v:.4f}" for k, v in numbers.items())


@torch.no_grad()
def scores(model, batches, scale_free, shaped=True):
    model.eval()
    each = {"": [], "_scaled": []} if scale_free else {"": []}
    for batch in batches:
        notes, cameras, truths = on_gpu(*batch)
        for s, t in zip(model(notes, cameras), truths):
            for kind, clips in each.items():
                clips.append({k: v.item() for k, v in score(s, t, kind == "_scaled", shaped).items()})
    means = {kind: {k: np.nanmean([c[k] for c in clips]) for k in clips[0]} for kind, clips in each.items()}
    for mean in means.values():
        mean.update({k: mean[k] / mean["far_pairs"] for k in ("far_turning", "far_never_turning")} | {k: mean[k] / mean["moved_pairs"] for k in ("moved_off_cm", "moved_off_along_cm", "moved_truly_cm")} | {k: mean[k] / mean["far_moved_pairs"] for k in ("far_moved_off_cm", "far_moved_truly_cm")} | {f"{where}_{k}": mean[f"{where}_{k}"] / mean[f"{where}_{of}"] for where in ("air", "floor") for k, of in dict(moved_off_along_cm="moved_pairs", distance_cm="frames").items()} | {f"far_movers_{name}_{k}": mean[f"far_movers_{name}_{k}"] / mean[f"far_movers_{name}_pairs"] for name in ("since_seen", "step") for k in ("turning", "still")} | dict(still_off_cm=mean["still_off_cm"] / mean["still_pairs"]) | ({k: mean[k] / mean[of] for k, of in dict(far_movers_held="far_movers", movers_held="movers", stills_held="stills").items()} if "movers" in mean else {}))
    return {kind: (means[kind], printed(means[kind]) + "".join(f" {k} per clip " + " ".join(f"{c[k]:.3f}" for c in clips) for k in PER_CLIP if k in clips[0])) for kind, clips in each.items()}


def blind_scores(args):
    if len(args.clips) < 2:
        raise ValueError("another clip's notes need at least 2 clips")
    model = kept_model(args.init)
    late = "last_passes" in model.options
    on_disk(args.clips, [SOLIDS], late)
    keep_cameras(args.clips)
    notes, cameras, truths = zip(*DataLoader(Clips(args.clips, tracked=True, last_passes=late), args.batch, num_workers=args.workers, collate_fn=together))
    others = list(zip(*[torch.cat(n).roll(1, 0).split(args.batch) for n in zip(*notes)])), torch.cat(cameras).roll(1, 0).split(args.batch)
    for said_from, given in dict(own_notes=(notes, cameras), zeroed_notes=([[torch.zeros_like(n) for n in given] for given in notes], cameras), another_clips_notes=others).items():
        torch.manual_seed(0)
        for kind, (_, line) in scores(model, zip(*given, truths), args.scale_free).items():
            print(f"score {args.init} {said_from}{kind} {line}", flush=True)


def rate_share(step, steps):
    return min(1, (step + 1) / WARM_UP) * (1 + math.cos(math.pi * step / steps)) / 2


def average_in(kept, new, count):
    torch._foreach_lerp_(kept, new, 1 - min(AVERAGE, (1 + count.item()) / (10 + count.item())))


def keep_scores(model, scored, step, args):
    found = {}
    for part, batches in scored.items():
        each_kind = scores(model, batches, args.scale_free, not args.no_shapes)
        found[part] = each_kind[""][0]
        for kind, (_, line) in each_kind.items():
            line = f"step {step} {part}{kind} {line}"
            print("score", line, flush=True)
            with open(args.out / "scores.txt", "a") as kept:
                kept.write(line + "\n")
    return found


def train(args):
    names, val = args.clips[:args.many], args.val
    on_disk(names + val, [SOLIDS], args.last_passes)
    on_disk(names, [CUBOIDS] if args.copy else [], args.last_passes)
    args.out.mkdir(parents=True)
    keep_cameras(names + val)
    loader = DataLoader(Clips(names, boxed=args.copy, outlined=args.outline, shaped=not args.no_shapes, last_passes=args.last_passes, any_origin=args.any_origin, any_scale=args.any_scale), args.batch, sampler=shuffled_forever(len(names)), num_workers=args.workers, worker_init_fn=meshes_freed_early, collate_fn=together, pin_memory=True)
    scored = {part: list(DataLoader(Clips(some, tracked=True, shaped=not args.no_shapes, last_passes=args.last_passes), args.batch, num_workers=args.workers, collate_fn=together)) for part, some in dict(train=names[:SCORED], val=val).items() if some}
    model = ShapeSlots([name for name in OPTIONS if getattr(args, name)]).cuda()
    if args.init:
        kept = torch.load(args.init)
        given = model.load_state_dict(kept, strict=False)
        assert not given.unexpected_keys and set(given.missing_keys) == model.state_dict().keys() - ShapeSlots(options_of(kept)).state_dict().keys(), given
    print(f"{len(names)} clips, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M weights", flush=True)
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups.setdefault((PI4_RATE if name.startswith("last_passes.") else RATE, args.weight_decay if name.endswith("weight") and p.ndim > 1 else 0), []).append(p)
    learns = torch.optim.AdamW([dict(params=params, lr=lr, weight_decay=decay) for (lr, decay), params in groups.items()])
    rate = torch.optim.lr_scheduler.LambdaLR(learns, lambda step: rate_share(step, args.steps))
    averaged = AveragedModel(model, multi_avg_fn=average_in)
    poses = WEIGHTS | (dict(mask=MASK_WEIGHT) if args.mask_loss else {})
    poses |= dict(moved=MOVED_WEIGHT) if args.moved_points else {}
    poses |= dict(moves=MOVES_WEIGHT) if args.moves else {}
    poses |= {f"early_{k}": v for k, v in poses.items()}
    begun, reached, weights = 0, 0, poses | ({} if args.no_shapes else COPY_WEIGHTS if args.copy else SHAPE_WEIGHTS) | (OUTLINE_WEIGHTS if args.outline else {})
    if args.resume:
        left = torch.load(args.init.with_suffix(".resume.pt"))
        for part, name in ((model, "model"), (averaged, "averaged"), (learns, "learns"), (rate, "rate")):
            part.load_state_dict(left[name])
        begun, reached = left["step"], left["reached"]
        torch.manual_seed(begun + args.seed)
    if begun == 0:
        began = time.time()
        keep_scores(model, scored, 0, args)
        print(f"scored in {time.time() - began:.0f}s", flush=True)
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ended = time.time()
    for step, batch in zip(range(begun + 1, args.steps + 1), loader):
        waited = time.time() - ended
        notes, cameras, truths = on_gpu(*batch)
        shown = random_half(len(cameras)) if args.hide_patches else None
        truths = [t | dict(shown=h) for t, h in zip(truths, shown)] if args.hide_patches else truths
        each = [losses(s, t, args.copy, args.scale_free, args.outline, not args.no_shapes, args.squared_turning, args.moved_points, args.turning_pairs)[0] for s, t in zip(model(notes, cameras, shown), truths)]
        made = {k: torch.stack([e[k] for e in each]).mean() for k in weights}
        total = sum(weights[k] * v * (1 if k in poses else min(1, step / SHAPES_IN)) for k, v in made.items())
        learns.zero_grad()
        total.backward()
        size = nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
        learns.step()
        rate.step()
        averaged.update_parameters(model)
        torch.cuda.synchronize()
        print(f"step {step} total {total:.4f} " + printed(made) + f" rate {rate.get_last_lr()[-1]:.2e} grad {size:.2f} {time.time() - ended:.2f}s, {waited:.2f}s of it waiting for clips, {torch.cuda.max_memory_allocated() / 2**20:.0f}MiB", flush=True)
        if step % args.every == 0 or step in SCORED_EARLY:
            each_part = keep_scores(averaged.module, scored, step, args)
            reached = reached + 1 if min(each_part["train"][k] for k in ("apd_moving_seen", "apd_moving_hidden")) >= BAR else 0
            torch.save(averaged.module.state_dict(), args.out / f"step{step}.pt")
            whole = args.out / f"step{step}.resume.pt"
            torch.save(dict(model=model.state_dict(), averaged=averaged.state_dict(), learns=learns.state_dict(), rate=rate.state_dict(), step=step, reached=reached), whole.with_suffix(".half"))
            whole.with_suffix(".half").rename(whole)
            if args.stop_at_bar and reached >= 2:
                print(f"moving APD at least {BAR} on two scorings in a row, stopped at step {step}", flush=True)
                break
        ended = time.time()
    return averaged.module


@torch.no_grad()
def load(model, name, frame):
    notes, cameras, _ = on_gpu(*together([Clips([name])[0]]))
    scene = into_mujoco(model(notes, cameras)[0], frame)
    print(f"MuJoCo holds {scene.nbody - 1} bodies of {scene.ngeom - 1} shapes; gravity {scene.opt.gravity.round(2)}")
    mujoco.mj_step(scene, mujoco.MjData(scene))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("clips", nargs="+")
    args.add_argument("--val", nargs="+", default=[])
    args.add_argument("--many", type=int)
    args.add_argument("--batch", type=int, default=5)
    args.add_argument("--workers", type=int, default=8)
    args.add_argument("--zero", action="store_true")
    args.add_argument("--steps", type=int)
    args.add_argument("--clip", type=float, default=50.0)
    args.add_argument("--stop_at_bar", action="store_true")
    args.add_argument("--every", type=int, default=500)
    args.add_argument("--out", type=Path)
    args.add_argument("--scene", action="store_true")
    args.add_argument("--init", type=Path)
    args.add_argument("--resume", action="store_true")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument("--copy", action="store_true")
    args.add_argument("--blind", action="store_true")
    args.add_argument("--scale_free", action="store_true")
    args.add_argument("--outline", action="store_true")
    args.add_argument("--squared_turning", action="store_true")
    args.add_argument("--turning_pairs", action="store_true")
    for option in OPTIONS:
        args.add_argument(f"--{option}", action="store_true")
    args.add_argument("--no_shapes", action="store_true")
    args.add_argument("--weight_decay", type=float, default=0)
    args.add_argument("--any_origin", action="store_true")
    args.add_argument("--moved_points", action="store_true")
    args.add_argument("--any_scale", action="store_true")
    args.add_argument("--hide_patches", action="store_true")
    args = args.parse_args()
    assert args.scale_free or not args.any_scale, "a clip in any scale needs --scale_free"
    assert not (args.any_origin and args.outline), "the outline loss reads cameras that stay at frame 0"
    assert not (args.hide_patches and (args.last_passes or args.surface_points)), "Pi4's last passes and the surface points read every patch"
    assert not (args.turning_pairs and args.squared_turning), "one turning loss: over all pairs, or since frame 0"
    args.clips, args.val = listed(args.clips), listed(args.val)
    torch.manual_seed(args.seed)
    if args.zero:
        distance_check()
        for clip in args.clips:
            copy_check(clip) if args.copy else zero_check(clip, args.scale_free, args.outline)
    elif args.blind:
        blind_scores(args)
    else:
        model = train(args)
        if args.scene:
            load(model, args.clips[0], -1)
