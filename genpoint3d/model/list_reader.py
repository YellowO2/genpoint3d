import math
from functools import cache

import numpy as np
import torch
import torch.nn as nn

from genpoint3d.model.data import MOVI

READER, WIDTH, LAYERS, WAVES, AT_ONCE, RIM, CELLS = MOVI.parent / "blocks384/reader.pt", 512, 8, 8, 2 ** 16, 0.1, 16


# box: Reads a shape's list at a spot in its ball: how far the skin is, less than zero inside
class Compact(nn.Module):
    cut = math.inf

    def __init__(self, length):
        super().__init__()
        heard = length + 3 + 3 + 6 * WAVES
        self.layers = nn.ModuleList(nn.Linear(heard if i == 0 else WIDTH + heard if i == LAYERS // 2 else WIDTH, WIDTH) for i in range(LAYERS))
        self.say = nn.Linear(WIDTH, 1)
        for layer in self.layers:
            nn.init.normal_(layer.weight, 0, math.sqrt(2 / WIDTH)), nn.init.zeros_(layer.bias)
        nn.init.normal_(self.say.weight, 2 * math.sqrt(math.pi / WIDTH), 1e-6), nn.init.constant_(self.say.bias, -0.5)

    def forward(self, lists, points):
        turns = points[..., None] * 2.0 ** torch.arange(WAVES, device=points.device)
        heard = torch.cat([lists[:, None].expand(-1, points.shape[1], -1), points, points, turns.sin().flatten(-2), turns.cos().flatten(-2)], -1)
        x = heard
        for i, layer in enumerate(self.layers):
            x = layer(torch.cat([x, heard], -1) if i == LAYERS // 2 else x).relu()
        with torch.autocast("cuda", enabled=False):
            return self.say(x.float())[..., 0]


class Plain(nn.Module):
    cut = 0.1

    def __init__(self, length):
        super().__init__()
        widths = [length + 3 if i == 0 else WIDTH + length + 3 if i == LAYERS // 2 else WIDTH for i in range(LAYERS)]
        self.layers = nn.ModuleList(nn.utils.parametrizations.weight_norm(nn.Linear(w, WIDTH)) for w in widths)
        self.say = nn.Linear(WIDTH, 1)

    def forward(self, lists, points):
        heard = torch.cat([lists[:, None].expand(-1, points.shape[1], -1), points], -1)
        x = heard
        for i, layer in enumerate(self.layers):
            x = layer(torch.cat([x, heard], -1) if i == LAYERS // 2 else x).relu()
        return self.say(x)[..., 0].float().tanh()


READERS = dict(compact=Compact, plain=Plain)


@cache
def frozen():
    kept = torch.load(READER, map_location="cuda")
    reader = READERS[kept["kind"]](kept["length"]).cuda().requires_grad_(False)
    reader.load_state_dict(kept["reader"])
    return reader


# box: Outside its cube a shape is at least the rim away, so the reader is only asked inside
@torch.no_grad()
def distance(lists, points):
    out = (points - points.clamp(-1, 1)).norm(dim=-1) + RIM
    held = points.abs().amax(-1) <= 1
    which, _ = held.nonzero(as_tuple=True)
    for own, at, where in zip(which.split(AT_ONCE), points[held].split(AT_ONCE), held.nonzero().split(AT_ONCE)):
        with torch.autocast("cuda", torch.bfloat16):
            out[tuple(where.T)] = frozen()(lists[own], at[:, None])[:, 0]
    return out


# box: Off from the true distance; past where the reader was taught distances, only the side counts
def off_by(said, true):
    cut = frozen().cut
    return torch.where(true.abs() < cut, (said - true).abs(), (cut - true.sign() * said).clamp_min(0))


# box: Spots spread evenly over the small cells of the cube that the shape may touch, and how much room those cells take
@torch.no_grad()
def spots_in(lists, count):
    side = (torch.arange(CELLS, device=lists.device) + 0.5) / CELLS * 2 - 1
    cells = torch.stack(torch.meshgrid(side, side, side, indexing="ij"), -1).view(-1, 3)
    near = distance(lists, cells.expand(len(lists), -1, 3)) < RIM
    chosen = cells[torch.multinomial(near + 1e-9, count, replacement=True)]
    return chosen + (torch.rand_like(chosen) * 2 - 1) / CELLS, near.sum(-1) * (2 / CELLS) ** 3


@torch.no_grad()
def mesh_of(field, half, cells=96):
    from skimage.measure import marching_cubes

    rows = [torch.linspace(-h, h, cells, device="cuda") for h in half]
    grid = torch.cat([field(torch.stack(torch.meshgrid(some, *rows[1:], indexing="ij"), -1).view(1, -1, 3)).view(-1, cells, cells) for some in rows[0].split(8)]).cpu().numpy()
    if grid.min() >= 0 or grid.max() <= 0:
        return None
    corners, faces, _, _ = marching_cubes(grid, 0, spacing=[2 * h / (cells - 1) for h in half])
    return corners - np.array(half), faces
