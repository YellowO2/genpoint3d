# box: One stretchy shape with 9 knobs: how far any spot is from its skin, and its knobs and turn from the numbers a network says
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

FRAMES, PATCHES, NOTE = 24, 24, 2048
SIZE, PI4_METRES = 0.5, 6.0
LABELS, FPS = 384, 12.0
STRAIGHT, THROUGH, THIN_FLOOR = 2e-4, 0.8, 0.05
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


def grown(knobs, by):
    knobs = F.pad(knobs, (0, 9 - knobs.shape[-1]))
    return torch.cat([knobs[..., :3] * by, knobs[..., 3:4], knobs[..., 4:5] * by, knobs[..., 5:]], -1)


def half_width(size, dilate, taper):
    return size[..., 0] / 2 + (taper - 1).clamp_min(0) * size[..., :2].amin(-1) / 2 + dilate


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
    nearest, inside = torch.full_like(x, torch.inf), torch.zeros_like(x, dtype=torch.bool)
    for (ax, az), (bx, bz) in zip(polygon, polygon[1:] + polygon[:1]):
        ex, ez, px, pz = bx - ax, bz - az, x - ax, z - az
        t = ((px * ex + pz * ez) / (ex * ex + ez * ez).clamp_min(1e-12)).clamp(0, 1)
        gap = (px - t * ex) ** 2 + (pz - t * ez) ** 2
        nearest = torch.minimum(nearest, gap)
        inside = inside ^ (((az <= z) != (bz <= z)) & ((ex * pz - ez * px > 0) == (bz > az)))
    return (nearest + 1e-12).sqrt() * torch.where(inside, -1.0, 1.0)


# box: The hole, made as a modeller does: the top face, or the bottom one, pressed in from an opening of some width; the last stretch presses the floor out from its middle, and it is a pipe
def profile(knobs):
    wide, deep, high, _, _, taper, _, opening, pressed = knobs.unbind(-1)
    inner, half, from_top = torch.minimum(wide, deep) / 2, high / 2, pressed >= 0
    top, bottom, pressed = (taper - 1) * inner, torch.zeros_like(half), torch.where(from_top, pressed, -pressed)
    near, far = torch.where(from_top, top, bottom), torch.where(from_top, bottom, top)
    rim, end = (opening * (edge + inner) - inner for edge in (near, far))
    down, punched = (pressed / THROUGH).clamp_max(1) * (1 - THIN_FLOOR), (pressed - THROUGH) / (1 - THROUGH)
    foot, floor = rim + (end - rim) * down, half - high * down
    lip, ledge = (torch.where(punched > 0, punched * (edge + inner) - inner, -3 * inner) for edge in (end, foot))
    return [(lip, -half), (far, -half), (near, half), (rim, half), (foot, floor), (ledge, floor)], from_top


def superfrustum(points, knobs):
    x, y, z = points.unbind(-1)
    x, z = unbent(x, z, knobs[..., 2], knobs[..., 6])
    return straight(x, y, z, knobs)


def straight(x, y, z, knobs):
    wide, deep, _, roundness, dilate = knobs[..., :5].unbind(-1)
    r = roundness * torch.minimum(wide, deep) / 2
    qx, qy = x.abs() - wide / 2 + r, y.abs() - deep / 2 + r
    flat = length(qx.clamp_min(0), qy.clamp_min(0)) + torch.maximum(qx, qy).clamp_max(0) - r
    corners, from_top = profile(knobs)
    return polygon_distance(flat, torch.where(from_top, z, -z), corners) - dilate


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
    roundness, dilate, taper, bend, opening, pressed = raw[..., 3:].unbind(-1)
    roundness, dilate, taper, opening = HeldBetween.apply((1 + torch.stack([roundness, dilate, taper, opening])) / 2, LEAST, 1 - LEAST)
    dilate, taper = dilate * outer.amin(-1) / 2, 2 * taper
    core = outer - 2 * dilate[..., None]
    most = torch.atan2(core[..., 2] / 2, half_width(core, dilate, taper)) / (torch.pi / 2)
    return torch.cat([core, torch.stack([roundness, dilate, taper, HeldBetween.apply(bend, LEAST - 1, 1 - LEAST) * most, opening, HeldBetween.apply(pressed, -1, 1)], -1)], -1)


def waves(x):
    return torch.cat([x] + [f(x * math.pi * 2 ** k) for k in range(BANDS) for f in (torch.sin, torch.cos)], -1)
