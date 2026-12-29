# box: One stretchy shape with 8 knobs: how far any spot is from its skin, and its knobs and turn from the numbers a network says
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

FRAMES, PATCHES, NOTE = 24, 24, 2048
SIZE, PI4_METRES = 0.5, 6.0
LABELS, FPS = 384, 12.0
HAIRLINE, STRAIGHT = 0.05, 2e-4
BANDS, SIZE_RANGE, LEAST = 6, 8.0, 0.002
NOTES_SPREAD = Path(__file__).with_name("pi4_notes.npz")


def turn_from_6d(six):
    a = F.normalize(six[..., :3], dim=-1)
    b = F.normalize(six[..., 3:] - (a * six[..., 3:]).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack([a, b, torch.linalg.cross(a, b)], -1)


def squashed(x):
    return x / (1 + x * x).sqrt()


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


@dataclass
class Shapes:
    knobs: torch.Tensor
    turns: torch.Tensor
    shifts: torch.Tensor
    used: torch.Tensor

    def distance(self, points):
        own = torch.einsum("gpsi,gsij->gpsj", points[:, :, None] - self.shifts[:, None], self.turns)
        return superfrustum(own, self.knobs[:, None])


# box: A knob held between its two ends: at an end only the pull back in passes, and it never weakens
class HeldBetween(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, low, high):
        ctx.past = x < low, x > high
        return x.clamp(low, high)

    @staticmethod
    def backward(ctx, pull):
        below, above = ctx.past
        return pull.masked_fill(below & (pull > 0) | above & (pull < 0), 0), None, None


def knobs_from(raw):
    outer = SIZE * (SIZE_RANGE * squashed(raw[..., :3] / SIZE_RANGE)).exp()
    roundness, dilate, taper, bend, hollow = raw[..., 3:].unbind(-1)
    roundness, dilate, taper, hollow = HeldBetween.apply((1 + torch.stack([roundness, dilate, taper, hollow])) / 2, LEAST, 1 - LEAST)
    dilate, taper = dilate * outer.amin(-1) / 2, 2 * taper
    core = outer - 2 * dilate[..., None]
    most = torch.atan2(core[..., 2] / 2, half_width(core, dilate, taper)) / (torch.pi / 2)
    return torch.cat([core, torch.stack([roundness, dilate, taper, HeldBetween.apply(bend, LEAST - 1, 1 - LEAST) * most, hollow], -1)], -1)


def waves(x):
    return torch.cat([x] + [f(x * math.pi * 2 ** k) for k in range(BANDS) for f in (torch.sin, torch.cos)], -1)
