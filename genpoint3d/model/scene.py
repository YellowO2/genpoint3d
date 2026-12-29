from dataclasses import dataclass

import torch
import torch.nn.functional as F

from genpoint3d.model.patch_shapes import knobs_from
from genpoint3d.model.shape_slots import superfrustum, turn_from_6d
from genpoint3d.model.simple_shapes import FARTHEST, MARCH, TOUCHES, ways_of

MOVES = {"slide": 2, "push": 1, "grow": 1, "turn": 3, "stretch": 3, "press": 5}
SPOTS_TO_STAND = {"the photo": (0, 0), "left": (45, 15), "right": (-45, 15), "far left": (90, 15), "far right": (-90, 15), "above": (0, 60)}
SIEVE, NUDGE = 8, 1e-3


# box: The scene so far: a list of simple shapes, in the first camera's frame and Pi4's unit of that photo
@dataclass
class Scene:
    knobs: torch.Tensor
    turns: torch.Tensor
    middles: torch.Tensor
    colours: torch.Tensor
    sure: torch.Tensor
    there: torch.Tensor


def stands_at(place):
    deep = place[..., 3:].exp()
    return torch.cat([place[..., :2] * deep, deep], -1), place[..., 2:3].exp() * deep


# box: The scene so far as the player holds it: every shape's knobs and turn as the network writes them, and where it stands in the photo, how large and how deep
@dataclass
class Build:
    raw: torch.Tensor
    place: torch.Tensor
    there: torch.Tensor

    def shapes(self):
        (middles, size), knobs = stands_at(self.place), knobs_from(self.raw[..., :8])
        return torch.cat([knobs[..., :3] * size, knobs[..., 3:4], knobs[..., 4:5] * size, knobs[..., 5:]], -1), turn_from_6d(self.raw[..., 8:14]), middles

    def __getitem__(self, some):
        return Build(self.raw[some], self.place[some], self.there[some])


def written(raw, place):
    middle, size = stands_at(place)
    middle, size = middle + size * raw[..., 14:17], size[..., 0]
    deep = middle[..., 2].clamp_min(.05)
    return raw[..., :14], torch.stack([middle[..., 0] / deep, middle[..., 1] / deep, (size / deep).log(), deep.log()], -1)


def turned_by(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.linalg.matrix_exp(torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).unflatten(-1, (3, 3)))


# box: Engine does it: every shape slid, pushed along the line of sight, grown, turned, stretched and pressed at once, each by its own amounts
def moved(build, amounts):
    slide, push, grow, turn, stretch, press = amounts.split(list(MOVES.values()), -1)
    place = build.place + torch.cat([slide * build.place[..., 2:3].exp(), grow, push], -1)
    turned = turn_from_6d(build.raw[..., 8:14]) @ turned_by(turn)
    return torch.cat([build.raw[..., :8] + torch.cat([stretch, press], -1), turned[..., 0], turned[..., 1]], -1), place


# box: Where the player can stand: at the photo, or around the middle of what Pi4 saw, to the sides and above
def standing_spots(deep, rays):
    side, up = torch.tensor(list(SPOTS_TO_STAND.values()), device=deep.device).deg2rad().unbind(-1)
    none = torch.zeros_like(side)
    looks = turned_by(torch.stack([none, side, none], -1)) @ turned_by(torch.stack([-up, none, none], -1))
    ahead = F.pad(deep[:, None], (2, 0))
    return looks, ahead[:, None] - torch.einsum("sij,bj->bsi", looks, ahead), torch.einsum("sij,brj->bsri", looks, ways_of(rays))


# box: Engine draws the build from where the player stands: along every line of sight, which shape is met first, how far off, and which way it faces
@torch.no_grad()
def drawn(build, eyes, ways):
    knobs, turns, middles = build.shapes()
    eye = torch.einsum("bski,bkij->bskj", eyes[:, :, None] - middles[:, None], turns)
    way = torch.einsum("bsri,bkij->bskrj", ways, turns)
    wide, high, inner = knobs[..., :2], knobs[..., 2:3], knobs[..., :2].amin(-1, keepdim=True) / 2
    half = torch.cat([wide / 2 + inner * (knobs[..., 5:6] - 1).clamp_min(0), high / 2], -1) + knobs[..., 4:5]
    half = torch.where(knobs[..., 6:7] == 0, half, half.norm(dim=-1, keepdim=True))[:, None, :, None]
    one, other = ((side * half - eye[:, :, :, None]) / way for side in (-1, 1))
    enters, leaves = torch.minimum(one, other).amax(-1).clamp_min(0), torch.maximum(one, other).amin(-1).clamp_max(FARTHEST)
    outside = superfrustum(eye, knobs[:, None]) > 0
    b, s, k, r = pairs = ((enters < leaves) & (build.there[:, None] & outside)[..., None]).nonzero(as_tuple=True)
    line = (b * eyes.shape[1] + s) * ways.shape[2] + r
    start, along, knob, far, end = eye[b, s, k], way[pairs], knobs[b, k], enters[pairs], leaves[pairs]
    going, met = torch.arange(len(b), device=eyes.device), torch.full_like(far, torch.inf)
    a, w, n, f, e = start, along, knob, far, end
    for step in range(MARCH):
        away = superfrustum(a + f[:, None] * w, n)
        hit = away < TOUCHES * (f + .1)
        f = torch.where(hit, f, f + .8 * away)
        if step % SIEVE == SIEVE - 1:
            met[going] = torch.where(hit, f, torch.inf)
            on = (~hit & (f < e)).nonzero()[:, 0]
            if not len(on):
                break
            going, a, w, n, f, e = (x[on] for x in (going, a, w, n, f, e))
    nearest = torch.full((ways[..., 0].numel(),), torch.inf, device=eyes.device).scatter_reduce(0, line, met, "amin")
    wins = (met.isfinite() & (met == nearest[line])).nonzero()[:, 0]
    first = torch.full_like(nearest, -1, dtype=torch.long).index_put_((line[wins],), k[wins])
    at = start[wins] + met[wins, None] * along[wins]
    steps = NUDGE * (met[wins, None, None] + .1) * torch.eye(3, device=at.device)
    rise = superfrustum(at[:, None] + steps, knob[wins, None]) - superfrustum(at[:, None] - steps, knob[wins, None])
    faces = torch.zeros(len(nearest), 3, device=at.device).index_put_((line[wins],), torch.einsum("ni,nji->nj", F.normalize(rise, dim=-1), turns[b[wins], k[wins]]))
    return first.view(ways.shape[:3]), nearest.view(ways.shape[:3]), faces.view(ways.shape)
