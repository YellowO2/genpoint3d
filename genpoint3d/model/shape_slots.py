import itertools
import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

FRAMES, PATCHES, NOTE = 24, 24, 1024
WIDTH, HEADS = 256, 8
WARM_UP = 100
AVERAGE = 0.999
METRES, SIZE = 10.0, 0.5
PI4_METRES = 6.0
LABELS = 384
FPS = 12.0
HAIRLINE, STRAIGHT = 0.05, 2e-4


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

    def each(self, change):
        return Shapes(change(self.knobs), change(self.turns), change(self.shifts), change(self.used))

    def picked(self, slots):
        return self.each(lambda x: x[slots])

    def scaled(self, by):
        grows = torch.tensor([1, 1, 1, 0, 1, 0, 0, 0], dtype=bool, device=self.knobs.device)
        return replace(self, knobs=torch.where(grows, self.knobs * by, self.knobs), shifts=self.shifts * by)

    def distance(self, points):
        own = torch.einsum("gpsi,gsij->gpsj", points[:, :, None] - self.shifts[:, None], self.turns)
        return superfrustum(own, self.knobs[:, None])


def to_gpu(truth):
    return {k: v.cuda() if torch.is_tensor(v) else v for k, v in truth.items()}


def shuffled_forever(count):
    return itertools.chain.from_iterable(torch.randperm(count).tolist() for _ in itertools.count())


def printed(numbers):
    return " ".join(f"{k} {v:.4f}" for k, v in numbers.items())


def rate_share(step, steps):
    return min(1, (step + 1) / WARM_UP) * (1 + math.cos(math.pi * step / steps)) / 2


def average_in(kept, new, count):
    torch._foreach_lerp_(kept, new, 1 - min(AVERAGE, (1 + count.item()) / (10 + count.item())))
