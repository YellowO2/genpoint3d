# The close look: a square around one shape that stands, the photo and the engine's drawing of the build side by side in it, and the moves that shape needs
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from genpoint3d.model.player import FARTHEST_MOVE, quiet
from genpoint3d.model.scene import MOVES, Build, drawn, stands_at
from genpoint3d.model.shape_slots import squashed, turn_from_6d
from genpoint3d.model.simple_shapes import ways_of
from genpoint3d.model.whole_picture import looking_at

AROUND, DOTS, FINER, PHOTO, LAYER, TOLD, WIDE, KEPT, FARTHEST_OFF = 3., 128, 2, 3, 5, 18, 192, 16, 3.


def grid(side):
    along = 2 * (torch.arange(side, device="cuda") + .5) / side - 1
    return torch.stack(torch.meshgrid(along, along, indexing="ij")[::-1], -1)


# box: What lies in the square, three times the shape's size with the shape in its middle: the photo's own dots, the shape alone as the engine draws it, and the rest of the build; and how the shape stands now
@dataclass
class Close:
    raw: torch.Tensor
    place: torch.Tensor
    dots: torch.Tensor
    told: torch.Tensor

    @classmethod
    @torch.no_grad()
    def of(cls, build, batch, slot, own, photos):
        raw, place, own = build.raw[batch, slot], build.place[batch, slot], own[batch, 0]
        sight, half = looking_at(place), AROUND / 2 * place[:, 2:3].exp()
        spots = lambda side: place[:, None, None, :2] + half[:, None, None] * grid(side)
        photo = F.avg_pool2d(F.grid_sample(photos.permute(0, 3, 1, 2)[batch].float() / 255 - .5, 2 * spots(DOTS * FINER) / own[:, None, None], align_corners=False), FINER)
        ways, me = ways_of(spots(DOTS)).flatten(1, 2)[:, None], F.one_hot(slot, build.there.shape[1]).bool()
        layers = [layer(Build(build.raw[batch], build.place[batch], build.there[batch] & these, build.kind[batch]), ways, sight, *stands_at(place)) for these in (me, ~me)]
        told = torch.cat([raw[:, :8], (sight.mT @ turn_from_6d(raw[:, 8:14])).flatten(1), half / own], -1)
        return cls(raw, place, torch.cat([photo, *layers], 1), told)


# box: One layer of the drawing, dot by dot: is a shape met, how much nearer or farther than the shape's middle in its own size, and which way it faces against the line of sight
def layer(build, ways, sight, middle, size):
    first, far, faces = (x[:, 0] for x in drawn(build, torch.zeros_like(middle)[:, None], ways))
    off = torch.where(first >= 0, (far - middle.norm(dim=-1, keepdim=True)) / size, 0.).clamp(-FARTHEST_OFF, FARTHEST_OFF)
    return torch.cat([(first >= 0).float()[..., None], off[..., None], faces @ sight], -1).mT.unflatten(-1, (DOTS, DOTS))


class Again(nn.Module):
    def __init__(self, wide):
        super().__init__()
        self.think = nn.Sequential(nn.Conv2d(wide, wide, 3, 1, 1), nn.GroupNorm(8, wide), nn.GELU(), nn.Conv2d(wide, wide, 3, 1, 1), nn.GroupNorm(8, wide))

    def forward(self, x):
        return F.gelu(x + self.think(x))


def halved(wide, says):
    return nn.Sequential(nn.Conv2d(wide, says, 3, 2, 1), nn.GroupNorm(8, says), nn.GELU(), Again(says))


# box: New small eyes on the photo and the drawing together, every spot told how the shape stands, squeezed to one note, and the moves said from it, the turn against the line of sight
class Zoom(nn.Module):
    def __init__(self):
        super().__init__()
        self.eyes, self.told = nn.Sequential(halved(PHOTO + 2 * LAYER, WIDE // 4), halved(WIDE // 4, WIDE // 2), halved(WIDE // 2, WIDE)), nn.Linear(TOLD, WIDE)
        self.think = nn.Sequential(Again(WIDE), Again(WIDE), Again(WIDE))
        self.squeeze = nn.Sequential(nn.Conv2d(WIDE, KEPT, 1), nn.GELU(), nn.Flatten(), nn.Linear(KEPT * (DOTS // 8) ** 2, 256), nn.GELU())
        self.say = quiet(nn.Linear(256, sum(MOVES.values())))

    def forward(self, close):
        with torch.autocast("cuda", torch.bfloat16):
            said = self.say(self.squeeze(self.think(self.eyes(close.dots) + self.told(close.told)[..., None, None]))).float()
        slides, turned, forms = (FARTHEST_MOVE * squashed(said / FARTHEST_MOVE)).split([MOVES["slide"] + MOVES["push"], MOVES["turn"], MOVES["stretch"] + MOVES["press"]], -1)
        return torch.cat([slides, ((turn_from_6d(close.raw[:, 8:14]).mT @ looking_at(close.place)) * turned[:, None]).sum(-1), forms], -1)
