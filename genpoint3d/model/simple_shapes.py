import torch
import torch.nn as nn

from genpoint3d.model.shape_slots import knobs_from, superfrustum, turn_from_6d

WIDTH, SPOTS = 512, 2048
SIDE, INSIDE, CELLS, MARCH, FARTHEST, TOUCHES, LEAST_LOOK, OPENING = 24, 4, 24, 160, 400., 5e-4, -6., .3


def flat(wide, deep, high, roundness, taper, bend=0, dilate=-.95):
    return [wide, deep, high, roundness, dilate, taper, bend, OPENING, 0.]


rod, disc, pointed, block = flat(-.5, -.5, 1.1, .9, 0), flat(.9, .9, -1.2, .9, 0), flat(.9, .9, .7, .9, -.9), flat(.7, .7, .7, -.9, 0)
FORMS = ("box", "rod", "ball", "cone", "disc")


def standing(knobs, up):
    up = nn.functional.normalize(torch.tensor(up, dtype=torch.float), dim=0)
    x = nn.functional.normalize(torch.linalg.cross(torch.eye(3)[up.abs().argmin()], up), dim=0)
    return torch.cat([torch.tensor(knobs), x, torch.linalg.cross(up, x), torch.zeros(3)])


# box: One start for each kind of shape, in the order box, rod, ball, cone, disc
kind_starts = torch.stack([standing(knobs, (0, -1, 0)) for knobs in (block, rod, flat(.7, .7, .7, .9, 0, 0, .9), pointed, disc)])


# box: Which kind a shape is, by its true knobs: box, rod, ball, cone or disc
def form_of(knobs):
    box, rod, ball, cone, disc = range(len(FORMS))
    whole = knobs[:, :3] + 2 * knobs[:, 4:5]
    long = torch.where(whole[:, 2] > whole[:, :2].amax(-1), rod, disc)
    round_ = torch.where(knobs[:, 5] < .8, cone, long)
    as_ball = (2 * knobs[:, 4] > .7 * whole.amin(-1)) & (whole.amax(-1) < 1.3 * whole.amin(-1))
    return torch.where(as_ball, ball, torch.where(knobs[:, 3] > .5, round_, box))


def shape_of(raw):
    return knobs_from(raw[..., :9]), turn_from_6d(raw[..., 9:15]), raw[..., 15:18]


def knobs_away(shape, spots):
    knobs, turns, at = shape
    return superfrustum(torch.einsum("...si,...ij->...sj", spots - at[..., None, :], turns), knobs[..., None, :])


def best_of(raws, sures):
    return shape_of(raws[torch.arange(len(raws), device=raws.device), sures.argmax(-1)])


# box: Every distance counted as a share of how far away the spot is, so the floor is graded out to the horizon
def farther(spots, eye):
    return ((spots - eye[..., None, :]).norm(dim=-1) / eye.norm(dim=-1)[..., None]).clamp_min(.25)


def cells():
    line = (torch.arange(CELLS, device="cuda") + .5) / CELLS * 2 - 1
    return torch.stack(torch.meshgrid(line, line, line, indexing="ij"), -1).view(1, -1, 3)


def filled_by(shape):
    return torch.cat([knobs_away([x[one] for x in shape], cells()) < 0 for one in torch.arange(len(shape[0]), device="cuda").split(256)])


def overlap(one, other):
    return (one & other).sum(-1) / (one | other).sum(-1).clamp_min(1)


def flat_rays(device="cuda"):
    fine, step = SIDE * INSIDE, 1 / (SIDE * INSIDE)
    along = (torch.arange(fine, device=device) + .5) * step - .5 + 1 / 768
    return torch.stack(torch.meshgrid(along, along, indexing="ij")[::-1], -1).unfold(0, INSIDE, INSIDE).unfold(1, INSIDE, INSIDE).permute(0, 1, 3, 4, 2).reshape(SIDE ** 2, INSIDE ** 2, 2)


def ways_of(rays):
    return nn.functional.normalize(nn.functional.pad(rays, (0, 1), value=1.), dim=-1)


# box: The whole scene drawn: along every line of sight, which shape is met first and how far off
@torch.no_grad()
def scene_drawn(shape, ways):
    far, hit = torch.zeros(len(shape[0]), ways.shape[-2], device=ways.device), torch.zeros(len(shape[0]), ways.shape[-2], dtype=torch.bool, device=ways.device)
    closest, passed = torch.full_like(far, torch.inf), torch.zeros_like(far)
    for _ in range(MARCH):
        away = knobs_away(shape, far[..., None] * ways)
        nearer = away / (far + .1) < closest
        closest, passed = torch.where(nearer, away / (far + .1), closest), torch.where(nearer, far, passed)
        hit |= away < TOUCHES * (far + .1)
        far = torch.where(hit, far, (far + .8 * away).clamp_max(FARTHEST))
    first = torch.where(hit, far, torch.inf).min(0)
    return hit, far, passed, torch.where(first.values.isfinite(), first.indices, -1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.calm, self.ask, self.join = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.think = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def forward(self, x, heard=None):
        asks, keys, values = self.ask(self.calm(x)).unflatten(-1, (3, 8, -1)).permute(2, 0, 3, 1, 4)
        x = x + self.join(nn.functional.scaled_dot_product_attention(asks, keys, values, attn_mask=heard).transpose(1, 2).flatten(2))
        return x + self.think(x)


# box: The asks look at what is seen alone, mostly where each has marked its shape when marks are given and near its own place when places are given, then among themselves
class Asker(nn.Module):
    def __init__(self):
        super().__init__()
        self.calm, self.calm_seen, self.ask, self.told, self.join = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.even_asks, self.even_keys, self.among = nn.LayerNorm(WIDTH // 8), nn.LayerNorm(WIDTH // 8), Block()

    def forward(self, asks, seen, marks=None, heard=None):
        wants = self.even_asks(self.ask(self.calm(asks)).unflatten(-1, (8, -1)).transpose(1, 2))
        keys, values = self.told(self.calm_seen(seen)).unflatten(-1, (2, 8, -1)).permute(2, 0, 3, 1, 4)
        mostly = None if marks is None else nn.functional.logsigmoid(marks.detach().float()).clamp_min(LEAST_LOOK)[:, None]
        looked = nn.functional.scaled_dot_product_attention(wants.to(values.dtype), self.even_keys(keys).to(values.dtype), values, attn_mask=None if mostly is None else mostly.to(values.dtype))
        return self.among(asks + self.join(looked.transpose(1, 2).flatten(2)), heard)


def two(wide, says=WIDTH):
    return nn.Sequential(nn.Linear(wide, WIDTH), nn.GELU(), nn.Linear(WIDTH, says))


def ending(wide):
    end = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, wide))
    nn.init.normal_(end[-1].weight, std=1e-3), nn.init.zeros_(end[-1].bias)
    return end
