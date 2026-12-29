import itertools
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from genpoint3d.model.shape_slots import SIZE, SIZE_RANGE, knobs_from, squashed, superfrustum, turn_from_6d
from genpoint3d.model.simple_shapes import FARTHEST, FORMS, TOUCHES, form_of, kind_starts, ways_of

MOVES = {"slide": 2, "push": 1, "turn": 3, "stretch": 3, "press": 5}
SPOTS_TO_STAND = {"the photo": (0, 0)}
MARCH, SIEVE, NUDGE, DRAWN_SIDE, PICTURE_SIDE, DRAWN_TOGETHER, FORM_COUNTS = 64, 8, 1e-3, 96, 384, 512, (1., .25, 2.)
BACKGROUND, LIT, LIGHT = .45, (.35, .65), (.4, -.8, -.45)
NEXT_HUE, STRONG = .618034, (.45, 1., .7)
BENDS = math.pi / 3


# box: The scene so far: a list of simple shapes, in the first camera's frame and Pi4's unit of that photo
@dataclass
class Scene:
    knobs: torch.Tensor
    turns: torch.Tensor
    middles: torch.Tensor
    colours: torch.Tensor
    sure: torch.Tensor
    there: torch.Tensor


# box: The first photo's picture, flat as far as 60 degrees from straight ahead and bent round behind the camera past that, so a shape beside or behind it has a place too: where on it, and how deep
def stands_at(place):
    deep = place[..., 3:].exp()
    aside = place[..., :2].square().sum(-1, keepdim=True).clamp_min(math.tan(BENDS) ** 2).sqrt()
    angle, far = BENDS + (aside - math.tan(BENDS)) * math.cos(BENDS) ** 2, (1 + aside ** 2).sqrt()
    return torch.cat([place[..., :2] * far * angle.sin() / aside, far * angle.cos()], -1) * deep, place[..., 2:3].exp() * deep


def placed(middle):
    across = middle[..., :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
    angle = torch.atan2(across, middle[..., 2:])
    aside = math.tan(BENDS) + (angle - BENDS).clamp_min(0) / math.cos(BENDS) ** 2
    deep = torch.where(angle > BENDS, middle.norm(dim=-1, keepdim=True) / (1 + aside ** 2).sqrt(), middle[..., 2:]).clamp_min(.05)
    return torch.where(angle > BENDS, middle[..., :2] / across * aside, middle[..., :2] / deep), deep


# box: The scene so far as the player holds it: every shape's knobs and turn as the network writes them, where it stands in the photo, how large and how deep, and which kind from the menu it was made as
@dataclass
class Build:
    raw: torch.Tensor
    place: torch.Tensor
    there: torch.Tensor
    kind: torch.Tensor

    def shapes(self):
        (middles, size), knobs = stands_at(self.place), knobs_from(self.raw[..., :8])
        return torch.cat([knobs[..., :3] * size, knobs[..., 3:4], knobs[..., 4:5] * size, knobs[..., 5:]], -1), turn_from_6d(self.raw[..., 8:14]), middles

    def __getitem__(self, some):
        return Build(self.raw[some], self.place[some], self.there[some], self.kind[some])


# box: One way of writing size: the longest side is one, and how large the shape is stands in its place alone
def whole_in_place(raw, place):
    sides = SIZE_RANGE * squashed(raw[..., :3] / SIZE_RANGE)
    whole = sides.amax(-1, keepdim=True) + math.log(SIZE)
    inner = ((sides - whole) / SIZE_RANGE).clamp(-.999, .999)
    return torch.cat([SIZE_RANGE * inner / (1 - inner ** 2).sqrt(), raw[..., 3:]], -1), torch.cat([place[..., :2], place[..., 2:3] + whole, place[..., 3:]], -1)


def written(raw, place):
    middle, size = stands_at(place)
    middle, size = middle + size * raw[..., 14:17], size[..., 0]
    aside, deep = placed(middle)
    return whole_in_place(raw[..., :14], torch.cat([aside, (size[..., None] / deep).log(), deep.log()], -1))


def turned_by(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.linalg.matrix_exp(torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).unflatten(-1, (3, 3)))


# box: Engine does it: every shape slid, pushed along the line of sight, turned, stretched and pressed at once, each by its own amounts, slid and pushed by its own size; stretching all its sides alike is how it grows
def moved(build, amounts):
    slide, push, turn, stretch, press = amounts.split(list(MOVES.values()), -1)
    large = build.place[..., 2:3].exp()
    place = build.place + torch.cat([slide * large, torch.zeros_like(push), push * large], -1)
    turned = turn_from_6d(build.raw[..., 8:14]) @ turned_by(turn)
    return whole_in_place(torch.cat([build.raw[..., :8] + torch.cat([stretch, press], -1), turned[..., 0], turned[..., 1]], -1), place)


def form_stood(raw):
    return form_of(knobs_from(raw[..., :8]).flatten(0, -2)).view(raw.shape[:-1])


# box: Swap: a shape becomes another kind from the menu, where it stands, as large and turned as it was; a rod and a disc differ only in their sides, which stretching does
def swapped(raw, was, kind):
    pressed = kind_starts.to(raw.device)[:, 3:8]
    same = (pressed[was] == pressed[kind]).all(-1, keepdim=True)
    return torch.where(same, raw, torch.cat([raw[..., :3], pressed[kind], raw[..., 8:]], -1))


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
    of, slot = build.there.nonzero(as_tuple=True)
    if len(of) > DRAWN_TOGETHER and len(eyes) > 1:
        halves = [slice(0, len(eyes) // 2), slice(len(eyes) // 2, None)]
        return tuple(map(torch.cat, zip(*(drawn(build[some], eyes[some], ways[some]) for some in halves))))
    knobs, turns, middles = (x[of, slot] for x in build.shapes())
    eye = torch.einsum("nsi,nij->nsj", eyes[of] - middles[:, None], turns)
    way = torch.einsum("nsri,nij->nsrj", ways[of], turns)
    wide, high, inner = knobs[..., :2], knobs[..., 2:3], knobs[..., :2].amin(-1, keepdim=True) / 2
    half = torch.cat([wide / 2 + inner * (knobs[..., 5:6] - 1).clamp_min(0), high / 2], -1) + knobs[..., 4:5]
    half = torch.where(knobs[..., 6:7] == 0, half, half.norm(dim=-1, keepdim=True))[:, None, None]
    one, other = ((side * half - eye[:, :, None]) / way for side in (-1, 1))
    enters, leaves = torch.minimum(one, other).amax(-1).clamp_min(0), torch.maximum(one, other).amin(-1).clamp_max(FARTHEST)
    outside = superfrustum(eye, knobs[:, None]) > 0
    n, s, r = pairs = ((enters < leaves) & outside[..., None]).nonzero(as_tuple=True)
    line = (of[n] * eyes.shape[1] + s) * ways.shape[2] + r
    start, along, knob, far, end = eye[n, s], way[pairs], knobs[n], enters[pairs], leaves[pairs]
    going, met = torch.arange(len(n), device=eyes.device), torch.full_like(far, torch.inf)
    a, w, knobbed, f, e = start, along, knob, far, end
    for step in range(MARCH):
        away = superfrustum(a + f[:, None] * w, knobbed)
        hit = away < TOUCHES * (f + .1)
        f = torch.where(hit, f, f + .8 * away)
        if step % SIEVE == SIEVE - 1:
            met[going] = torch.where(hit, f, torch.inf)
            on = (~hit & (f < e)).nonzero()[:, 0]
            if not len(on):
                break
            going, a, w, knobbed, f, e = (x[on] for x in (going, a, w, knobbed, f, e))
    nearest = torch.full((ways[..., 0].numel(),), torch.inf, device=eyes.device).scatter_reduce(0, line, met, "amin")
    wins = (met.isfinite() & (met == nearest[line])).nonzero()[:, 0]
    first = torch.full_like(nearest, -1, dtype=torch.long).index_put_((line[wins],), slot[n[wins]])
    at = start[wins] + met[wins, None] * along[wins]
    steps = NUDGE * (met[wins, None, None] + .1) * torch.eye(3, device=at.device)
    rise = superfrustum(at[:, None] + steps, knob[wins, None]) - superfrustum(at[:, None] - steps, knob[wins, None])
    faces = torch.zeros(len(nearest), 3, device=at.device).index_put_((line[wins],), torch.einsum("ni,nji->nj", F.normalize(rise, dim=-1), turns[n[wins]]))
    return first.view(ways.shape[:3]), nearest.view(ways.shape[:3]), faces.view(ways.shape)


def picture_rays():
    along = (torch.arange(DRAWN_SIDE) + .5) / DRAWN_SIDE - .5
    return torch.stack(torch.meshgrid(along, along, indexing="ij")[::-1], -1).view(-1, 2)


# box: The same drawing as a picture, each shape in its own colour under one light, for the eyes that also look at the photo
def painted(first, faces, there):
    light, (dark, lit) = F.normalize(torch.tensor(LIGHT, device=first.device), dim=0), LIT
    nth = (there.cumsum(-1) - 1).clamp_min(0)
    strong = torch.tensor(STRONG, device=first.device)[nth % len(STRONG)][..., None]
    pure = ((6 * NEXT_HUE * nth[..., None] + torch.tensor([0., 4., 2.], device=first.device)) % 6 - 3).abs().sub(1).clamp(0, 1)
    own = (1 - strong + strong * pure)[torch.arange(len(first), device=first.device).view(-1, *[1] * (first.dim() - 1)), first]
    colours = own * (dark + lit * (faces @ light).clamp_min(0))[..., None]
    picture = torch.where(first[..., None] >= 0, colours, BACKGROUND).unflatten(-2, (DRAWN_SIDE, DRAWN_SIDE))
    return (255 * picture).byte()


# box: A true shape's numbers as the network would write them, in every way that gives the very same shape: a box on any of its sides, a rod or disc either way up
def ways_to_write(knobs, turns):
    assert (knobs[:, 6:] == 0).all()
    swaps = [torch.eye(3)[list(order)] * torch.tensor(signs) for order in itertools.permutations(range(3)) for signs in itertools.product((1., -1.), repeat=3)]
    any_side = torch.stack([one for one in swaps if one.det() > 0])
    upright = torch.eye(3).repeat(len(any_side), 1, 1)
    either_way = upright.clone()
    either_way[1::2] = torch.diag(torch.tensor([1., -1., -1.]))
    own = torch.stack([any_side, either_way, upright, upright, either_way]).to(knobs.device)[form_of(knobs)]
    outer = knobs[:, :3] + 2 * knobs[:, 4:5]
    inner = (torch.einsum("rgij,ri->rgj", own.abs(), outer) / SIZE).log() / SIZE_RANGE
    assert (inner.abs() < 1).all()
    none = torch.zeros_like(outer[:, 0])
    press = torch.stack([2 * knobs[:, 3] - 1, 4 * knobs[:, 4] / outer.amin(-1) - 1, knobs[:, 5] - 1, none, none - 1], -1)
    turned = turns[:, None] @ own
    return torch.cat([SIZE_RANGE * inner / (1 - inner ** 2).sqrt(), press[:, None].expand(-1, len(any_side), -1), turned[..., 0], turned[..., 1]], -1)


def form_off(raw, want):
    sides, press, turn = FORM_COUNTS
    return sides * (raw[..., :3] - want[..., :3]).abs().sum(-1) + press * (raw[..., 3:8] - want[..., 3:8]).abs().sum(-1) + turn * (turn_from_6d(raw[..., 8:14]) - turn_from_6d(want[..., 8:14])).abs().mean((-1, -2))


# box: The way of writing a true shape that is nearest to a shape that stands; a round one is spun, and a ball turned, to it
@torch.no_grad()
def nearest_way(ways, form, raw):
    stands, form = turn_from_6d(raw[..., None, 8:14]), form[..., None, None, None]
    turns = turn_from_6d(ways[..., 8:14])
    lean = turns.transpose(-1, -2) @ stands
    spin = torch.atan2(lean[..., 1, 0] - lean[..., 0, 1], lean[..., 0, 0] + lean[..., 1, 1])[..., None]
    x, y = turns[..., 0], turns[..., 1]
    spun = torch.stack([spin.cos() * x + spin.sin() * y, spin.cos() * y - spin.sin() * x, turns[..., 2]], -1)
    turns = torch.where(form == FORMS.index("ball"), stands.expand_as(turns), torch.where(form == FORMS.index("box"), turns, spun))
    ways = torch.cat([ways[..., :8], turns[..., 0], turns[..., 1]], -1)
    best = form_off(raw[..., None, :], ways).argmin(-1)
    return ways.gather(-2, best[..., None, None].expand(*best.shape, 1, 14))[..., 0, :]
