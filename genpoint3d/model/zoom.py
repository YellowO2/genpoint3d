# The close look: one window around every shape that stands, the photo and the build's own drawing cut to it and laid on each other, and the moves that shape needs said from what is off
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from genpoint3d.model.player import FARTHEST_MOVE, WAVES, Fix
from genpoint3d.model.scene import DRAWN_SIDE, MOVES, drawn, painted, picture_rays
from genpoint3d.model.shape_slots import squashed, turn_from_6d, waves
from genpoint3d.model.simple_shapes import SIDE, WIDTH, two, ways_of
from genpoint3d.model.whole_picture import looking_at

AROUND, DOTS, FINER, CUT, CREASE, NOTE = 1.5, 32, 3, 8, .9, 128


def grid(side):
    along = 2 * (torch.arange(side, device="cuda") + .5) / side - 1
    return torch.stack(torch.meshgrid(along, along, indexing="ij")[::-1], -1)


# box: The window: a square around where the shape stands now, one and a half times its size, never past the photo
@dataclass
class Window:
    middle: torch.Tensor
    half: torch.Tensor

    @classmethod
    def around(cls, place, own):
        return cls((place[:, :2] / own).clamp(-.5, .5), (AROUND / 2 * place[:, 2:3].exp() / own).clamp(1 / DRAWN_SIDE, .5))

    def spots(self, side):
        return self.middle[:, None, None] + self.half[:, None, None] * grid(side)

    def beside(self, place, own):
        return torch.cat([(place[:, :2] / own - self.middle) / self.half, (self.half * own).log() - place[:, 2:3]], -1).clamp(-4, 4)


def cut(pictures, batch, spots):
    return torch.cat([F.grid_sample(one[None], 2 * spots[batch == i].flatten(0, 1)[None], align_corners=False)[0].unflatten(1, (-1, spots.shape[2])).transpose(0, 1) for i, one in enumerate(pictures)])


# box: The build's drawing seen by the same eyes as the photo
def build_noted(see, build, own):
    ways = ways_of(picture_rays().cuda() * own)[:, None]
    first, _, faces = drawn(build, torch.zeros(len(own), 1, 3, device="cuda"), ways)
    return see(painted(first, faces, build.there)[:, 0])


# box: The build drawn again through every window: its edges, where another shape begins or a side turns, and which of it is the shape itself
def edges(build, own, batch, slot, spots):
    nth = torch.arange(len(batch), device="cuda") - torch.searchsorted(batch, batch)
    ways = torch.tensor([0., 0., -1.], device="cuda").repeat(len(own), nth.max() + 1, DOTS ** 2, 1)
    ways[batch, nth] = ways_of(spots.flatten(1, 2) * own[batch])
    first, _, faces = (x[batch, nth].unflatten(1, (DOTS, DOTS)) for x in drawn(build, torch.zeros(len(own), ways.shape[1], 3, device="cuda"), ways))
    differs = lambda a, b, u, v: (a != b) | (a >= 0) & ((u * v).sum(-1) < CREASE)
    edge = F.pad(differs(first[:, 1:], first[:, :-1], faces[:, 1:], faces[:, :-1]), (0, 0, 0, 1)) | F.pad(differs(first[:, :, 1:], first[:, :, :-1], faces[:, :, 1:], faces[:, :, :-1]), (0, 1))
    return torch.stack([edge, first == slot[:, None, None]], 1).float()


# box: What lies in the windows: the photo's notes, those less the build's, and the photo's own dots under the build's edges
@dataclass
class Close:
    beside: torch.Tensor
    notes: torch.Tensor
    apart: torch.Tensor
    dots: torch.Tensor
    edges: torch.Tensor

    @classmethod
    def of(cls, see, build, own, photo_notes, photos, batch, slot):
        place, wide = build.place[batch, slot], own[batch, 0]
        window = Window.around(place, wide)
        squares = lambda x: x.float().transpose(1, 2).unflatten(2, (SIDE, SIDE))
        notes = cut(squares(photo_notes), batch, window.spots(CUT))
        built = cut(squares(build_noted(see, build, own)), batch, window.spots(CUT))
        dots = F.avg_pool2d(cut(photos.permute(0, 3, 1, 2).float() / 255 - .5, batch, window.spots(DOTS * FINER)), FINER)
        return cls(window.beside(place, wide), notes, notes[:, -built.shape[1]:] - built, dots, edges(build, own, batch, slot, window.spots(DOTS)))

    def without(self, *parts):
        return replace(self, **{part: 0 * getattr(self, part) for part in parts})


def halved(wide, says):
    return nn.Sequential(nn.Conv2d(wide, says, 3, 2, 1), nn.GroupNorm(8, says), nn.GELU())


# box: New small eyes on the dots and edges, met by the cut notes, squeezed to one note a shape: what is off with it; the moves box says from that note, the shape's own and how it stands, the turn against the line of sight
class Zoom(nn.Module):
    def __init__(self, noted, built):
        super().__init__()
        self.photo, self.apart, self.eyes = nn.Conv2d(noted, NOTE, 1), nn.Conv2d(built, NOTE, 1), nn.Sequential(halved(5, NOTE // 2), halved(NOTE // 2, NOTE))
        self.meet, self.squeeze = halved(3 * NOTE, 2 * NOTE), nn.Sequential(two(2 * NOTE * (CUT // 2) ** 2 + 3), nn.LayerNorm(WIDTH))
        self.now, self.fix = nn.Sequential(two(17 + 4 * WAVES), nn.LayerNorm(WIDTH)), Fix(2)

    def forward(self, x, raw, place, own, close):
        sight = looking_at(place)
        turn = turn_from_6d(raw[:, 8:14])
        put = torch.cat([place[:, :2] / own, place[:, 2:3] - own.log(), place[:, 3:]], -1).clamp(-4, 4)
        with torch.autocast("cuda", torch.bfloat16):
            now = self.now(torch.cat([raw[:, :8], (sight.mT @ turn).flatten(1), waves(put)], -1))
            met = self.meet(torch.cat([self.photo(close.notes), self.apart(close.apart), self.eyes(torch.cat([close.dots, close.edges], 1))], 1))
            said = self.fix(x, now, self.squeeze(torch.cat([met.flatten(1), close.beside], -1))).float()
        slides, turned, presses = (FARTHEST_MOVE * squashed(said / FARTHEST_MOVE)).split([4, MOVES["turn"], 8], -1)
        return torch.cat([slides, ((turn.mT @ sight) * turned[:, None]).sum(-1), presses], -1)
