# The close look: one window around every shape that stands, the photo cut to it, and the moves that shape needs said from where it stands and what lies there
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from genpoint3d.model.player import FARTHEST_MOVE, WAVES, Fix
from genpoint3d.model.scene import DRAWN_SIDE, MOVES
from genpoint3d.model.shape_slots import squashed, turn_from_6d, waves
from genpoint3d.model.simple_shapes import SIDE, WIDTH, two
from genpoint3d.model.whole_picture import looking_at

AROUND, DOTS, FINER, CUT, NOTE = 1.5, 32, 3, 8, 128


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


# box: What lies in the windows: the photo's notes and the photo's own dots
@dataclass
class Close:
    beside: torch.Tensor
    notes: torch.Tensor
    dots: torch.Tensor

    @classmethod
    def of(cls, place, own, photo_notes, photos, batch, dots=DOTS):
        window = Window.around(place, own)
        notes = cut(photo_notes.float().transpose(1, 2).unflatten(2, (SIDE, SIDE)), batch, window.spots(CUT))
        return cls(window.beside(place, own), notes, F.avg_pool2d(cut(photos.permute(0, 3, 1, 2).float() / 255 - .5, batch, window.spots(dots * FINER)), FINER))


def halved(wide, says):
    return nn.Sequential(nn.Conv2d(wide, says, 3, 2, 1), nn.GroupNorm(8, says), nn.GELU())


# box: New small eyes on the dots, met by the cut notes, squeezed to one note a shape; the moves box says from that note, the shape's own and how it stands, the turn against the line of sight
class Zoom(nn.Module):
    def __init__(self, noted, dots=DOTS):
        super().__init__()
        halvings = (dots // CUT).bit_length() - 1
        wide = [3] + [NOTE >> k for k in reversed(range(halvings))]
        self.photo, self.eyes = nn.Conv2d(noted, NOTE, 1), nn.Sequential(*map(halved, wide, wide[1:]))
        self.meet, self.squeeze = halved(2 * NOTE, 2 * NOTE), nn.Sequential(two(2 * NOTE * (CUT // 2) ** 2 + 3), nn.LayerNorm(WIDTH))
        self.now, self.fix = nn.Sequential(two(17 + 4 * WAVES), nn.LayerNorm(WIDTH)), Fix(2)

    def forward(self, x, raw, place, own, close):
        sight = looking_at(place)
        turn = turn_from_6d(raw[:, 8:14])
        put = torch.cat([place[:, :2] / own, place[:, 2:3] - own.log(), place[:, 3:]], -1).clamp(-4, 4)
        with torch.autocast("cuda", torch.bfloat16):
            now = self.now(torch.cat([raw[:, :8], (sight.mT @ turn).flatten(1), waves(put)], -1))
            met = self.meet(torch.cat([self.photo(close.notes), self.eyes(close.dots)], 1))
            said = self.fix(x, now, self.squeeze(torch.cat([met.flatten(1), close.beside], -1))).float()
        slides, turned, presses = (FARTHEST_MOVE * squashed(said / FARTHEST_MOVE)).split([4, MOVES["turn"], 8], -1)
        return torch.cat([slides, ((turn.mT @ sight) * turned[:, None]).sum(-1), presses], -1)
