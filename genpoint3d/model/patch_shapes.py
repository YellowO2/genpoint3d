import argparse
import itertools
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader, Dataset

from genpoint3d.evaluate.score import SHORT_SIDE, within
from genpoint3d.model.data import MOVI
from genpoint3d.model.shape_slots import FRAMES, HEADS, METRES, NOTE, PATCHES, PI4_METRES, SIZE, WIDTH, Shapes, average_in, bent, half_width, no_hole, printed, rate_share, shuffled_forever, squashed, superfrustum, to_gpu, turn_from_6d

BLOCKS, BANDS = 2, 6
ASKED, ASKED_SCORED = 256, 1024
ON_BODIES, ON_FLOOR = 0.75, 0.15
SKY = 6.0
SUREST_WORST, JOIN_FRAMES = 1.0, (0, 8, 16, 23)
SEEN_BY = dict(well=(12, math.inf), small=(0, 12), middle=(12, 101), big=(101, math.inf))
HEARD, MATES, BESIDE, REACH, HEARD_SCORED = 256, 192, 64, 2, 1024
POOLS, CODE, SAME, FEWEST_SAY, COMPARED = 2, 16, 8.0, 2, 32
PULL_PLACE, PULL_TURN, PULL_FORM, PULL_KIND, PULL_INSIDE, PULL_SHARP, PULL_POINTS, SEEN_POINTS, UNDER, HUGE = 5.0, 3.0, 1 / 3, 1.0, 4.0, 0.1, 128, 32, 0.02, 1.4
NEAR_SKIN, SEEN_THROUGH, UNSEEN = 0.02, 0.95, 0.25
MADE_UP, CLEARLY_SEEN, OVERLAPS = MOVI.parent / "blocks384", 60, 0.5
NOTES_SPREAD = Path(__file__).with_name("pi4_notes.npz")
RATE, FIRST_DISTANCE = 1e-3, 8.0
FLAT_OVER, FLAT_AFTER, FLAT_RISE, OFF_GROUND, FITTED, NOTES_ON_CARD = 2, 3, 0.01, 0.1, 0.9, 50
UNTAUGHT, TURN_UNTAUGHT, MOVES, TIMED, OFTEN = 1.8, 57.0, 0.97, (25, 125), 5000
SIZE_RANGE, START_KNOBS, START_TURN = 8.0, (0, 0, 0, 0, -0.95, 0, 0, -0.89), (1, 0, 0, 0, 1, 0)
FORM, EACH_FRAME, LEAST = 10, 9, 0.002
ROUND, NARROW_OFF, BEND_OFF, RIM_OFF, HOLLOW = 0.5, 0.25, 0.15, 0.35, 0.3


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


def still_shapes(knobs):
    count = len(knobs)
    return Shapes(knobs, torch.eye(3, device=knobs.device).expand(count, 1, 3, 3), knobs.new_zeros(count, 1, 3), knobs.new_ones(count, 1))


# box: Each asked patch says one shape: its form, its place and turn in every frame as its own camera sees them, and how sure it is
@dataclass
class Answers:
    shapes: Shapes
    turns: torch.Tensor
    shifts: torch.Tensor
    votes: torch.Tensor
    off: torch.Tensor
    code: torch.Tensor

    @classmethod
    def said(cls, form, each_frame, eyes, rays, looks, code):
        distance = FIRST_DISTANCE * form[:, 8].exp()
        shapes = still_shapes(knobs_from(form[:, None, :8] + form.new_tensor(START_KNOBS))).scaled((distance / METRES)[:, None, None])
        shifts = (eyes + rays * distance[:, None])[:, None] + each_frame[..., 6:] @ looks.transpose(-1, -2) * distance[:, None, None]
        return cls(shapes, looks[:, None] @ turn_from_6d(each_frame[..., :6] + form.new_tensor(START_TURN)), shifts, shifts, form[:, 9], code)

    @classmethod
    def together(cls, parts):
        knobs, *rest = (torch.cat(x) for x in zip(*((one.shapes.knobs, one.turns, one.shifts, one.votes, one.off, one.code) for one in parts)))
        return cls(still_shapes(knobs), *rest)

    def picked(self, some):
        return Answers(self.shapes.picked(some), self.turns[some], self.shifts[some], self.votes[some], self.off[some], self.code[some])

    # box: A shape's place in every frame is said by all its patches together: the mean of what each says, weighed by the chance it is the same shape times a learned trust
    def placed_together(self, count, trust):
        told, shared = (trust[..., None] * self.votes).flatten(1), []
        for some in self.code[:count].split(ASKED_SCORED):
            mates = same_shape(some, self.code).sigmoid()
            shared.append((mates @ told).unflatten(1, (FRAMES, 3)) / (mates @ trust)[..., None])
        return replace(self.picked(slice(count)), shifts=torch.cat(shared))

    def inside(self, world, t):
        return superfrustum((world - self.shifts[:, t, None]) @ self.turns[:, t], self.shapes.knobs) < 0

    def half_box(self):
        wide, deep, high, _, dilate, taper, bend, _ = self.shapes.knobs[:, 0].unbind(-1)
        return torch.stack([wide * taper.clamp_min(1) / 2 + bend.abs() * high / 2, deep * taper.clamp_min(1) / 2, high / 2], -1) + dilate[:, None]

    def in_box(self, count):
        return (torch.rand(len(self.turns), count, 3, device=self.turns.device) * 2 - 1) * self.half_box()[:, None]


# box: Same shape as me? Yes when two patches' codes are near
def same_shape(codes, others):
    return SAME - (codes.square().sum(-1)[..., None] + others.square().sum(-1)[..., None, :] - 2 * codes @ others.transpose(-1, -2))


# box: One round: a patch reads the notes of every frame, hears the other patches, looks across its own frames, thinks
class PatchBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ask, self.read, self.over_time = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.Linear(WIDTH, 3 * WIDTH)
        self.query, self.looked, self.timed = nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH)
        self.before_time, self.ask_others = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.hear, self.heard = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
        self.think = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 4 * WIDTH), nn.GELU(), nn.Linear(4 * WIDTH, WIDTH))

    def attend(self, *asked, lean=None):
        q, k, v = (x.flatten(0, 1).unflatten(-1, (HEADS, -1)).transpose(1, 2) for x in asked)
        return F.scaled_dot_product_attention(q, k, v, lean).transpose(1, 2).flatten(-2).unflatten(0, asked[0].shape[:2])

    def forward(self, x, notes, same, told):
        x = x + self.looked(self.attend(self.query(self.ask(x)), *notes))
        q, *own = self.hear(self.ask_others(x)).chunk(3, -1)
        told = told or [F.pad(one, (0, 0, 0, 1)) for one in own]
        x = x + self.heard(self.attend(q, *told, lean=F.pad(F.logsigmoid(same), (0, 1)).repeat_interleave(FRAMES, 0)[:, None].to(q.dtype)))
        over = x.transpose(1, 2)
        x = x + self.timed(self.attend(*self.over_time(self.before_time(over)).chunk(3, -1))).transpose(1, 2)
        return x + self.think(x), told


def rays_of(camera):
    first, second, at, lens = camera.split((3, 3, 3, 1), -1)
    turn = torch.stack([first, second, torch.linalg.cross(first, second)], -1)
    side = ((torch.arange(PATCHES, device=camera.device) + 0.5) / PATCHES * 2 - 1) / 2
    down, across = torch.meshgrid(side, side, indexing="ij")
    seen = torch.stack([across, down, torch.ones_like(down)], -1).flatten(0, 1)
    seen = torch.cat([seen[:, :2] / lens[..., None], seen[:, 2:].expand(*lens.shape[:-1], -1, 1)], -1)
    return PI4_METRES * at, seen @ turn.transpose(-1, -2), turn


def waves(x):
    return torch.cat([x] + [f(x * math.pi * 2 ** k) for k in range(BANDS) for f in (torch.sin, torch.cos)], -1)


# box: A patch's 24 copies put together, each weighed by a learned trust
def trusted(trust, x):
    return (trust(x).softmax(1) * x).sum(1)


# box: Looks at Pi4's notes from the asked patch, through the whole video; every patch hears the same few hundred others, first all of them, then those that see the same shape
class PatchShapes(nn.Module):
    def __init__(self, rounds=BLOCKS):
        super().__init__()
        for name, kept in np.load(NOTES_SPREAD).items():
            self.register_buffer(name, torch.from_numpy(kept))
        self.note, self.line = nn.Linear(NOTE, WIDTH), nn.Sequential(nn.Linear(6 * (1 + 2 * BANDS), WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.asked_note, self.asked_line, self.asked_frame, self.frame = nn.Linear(NOTE, WIDTH), nn.Linear(WIDTH, WIDTH), nn.Embedding(FRAMES, WIDTH), nn.Embedding(FRAMES, WIDTH)
        self.blocks = nn.ModuleList(PatchBlock() for _ in range(rounds))
        self.done, self.code = nn.LayerNorm(WIDTH), nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, CODE))
        self.form, self.each_frame = (nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, out)) for out in (FORM, EACH_FRAME))
        self.trust_code, self.trust_form = nn.Linear(WIDTH, 1), nn.Linear(WIDTH, 1)
        self.trust_place = nn.Linear(WIDTH, 1)
        for last, spread in ((self.form[-1], 1e-3), (self.each_frame[-1], 1e-3), (self.trust_code, 0), (self.trust_form, 0), (self.trust_place, 0)):
            nn.init.zeros_(last.bias)
            nn.init.normal_(last.weight, std=spread)

    def rounds(self, start, notes, heard_code=None, told=None):
        x, said = start[:, None] + self.frame.weight[None, :, None], []
        same = torch.full((*start.shape[:2], (start if heard_code is None else heard_code).shape[1]), SAME, device=x.device)
        for i, block in enumerate(self.blocks):
            if i == len(self.blocks) - min(POOLS, len(self.blocks) - 1):
                with torch.autocast("cuda", enabled=False):
                    code = self.code(trusted(self.trust_code, x.float()))
                    same = same_shape(code, code if heard_code is None else heard_code)
            x, own = block(x, notes[i], same, told and told[i])
            said.append(own)
        return self.done(x).float(), code, said

    def forward(self, notes, camera, heard, asked):
        clips, notes = torch.arange(len(asked), device=asked.device)[:, None], (notes.float() - self.notes_middle) / self.notes_spread
        eyes, rays, looks = rays_of(camera)
        with torch.autocast("cuda", torch.bfloat16):
            lines = self.line(waves(torch.cat([rays, (eyes / METRES)[:, :, None].expand_as(rays)], -1)))
            keys = self.note(notes.unflatten(1, (FRAMES, -1))) + lines
            keys = [block.read(keys).chunk(2, -1) for block in self.blocks]
            start = lambda some: self.asked_note(notes[clips, some]) + self.asked_line(lines.flatten(1, 2)[clips, some]) + self.asked_frame(some // PATCHES ** 2)
            *own, said = self.rounds(start(heard), keys)
            x, code = (torch.cat(one, -2) for one in zip(*(self.rounds(start(some), keys, own[1], said)[:2] for some in asked.split(ASKED_SCORED, 1)), own))
        every = torch.cat([asked, heard], 1)
        frames = every // PATCHES ** 2
        lines_said = eyes[clips, frames], rays.flatten(1, 2)[clips, every], looks[clips, frames]
        trust = self.trust_place(x)[..., 0].transpose(1, 2).sigmoid()
        votes = [Answers.said(*one) for one in zip(self.form(trusted(self.trust_form, x)), self.each_frame(x).transpose(1, 2), *lines_said, code)]
        return [one.placed_together(asked.shape[1], sure) for one, sure in zip(votes, trust)], own[1]


def kept_model(path):
    kept = {k.removeprefix("module."): v for k, v in torch.load(path, map_location="cpu")["averaged"].items() if k != "n_averaged"}
    model = PatchShapes(len({k.split(".")[1] for k in kept if k.startswith("blocks.")})).cuda()
    model.load_state_dict(kept)
    return model


# box: The true scene, for grading only
@dataclass
class Scenes(Dataset):
    names: list

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        return torch.from_numpy(np.load(MADE_UP / f"{name}.pi4motion384.npy")).flatten(0, 2), made_up_camera(name), made_up(name)


# box: Where the cameras stand as a shape sees them, and the frames that see any of it
def watched(truth, body):
    eyes = torch.einsum("qtij,qti->qtj", truth["turns"][body], truth["eyes"] - truth["shifts"][body])
    return eyes, (truth["hit"].view(FRAMES, -1) == body[:, None, None]).any(-1)


# box: A spot of skin faces the camera in some frame that sees its shape
def ever_faced(eyes, watching, at, out):
    return ((torch.einsum("qti,qni->qtn", eyes, out) > (at * out).sum(-1)[:, None]) & watching[..., None]).any(1)


def weight_of(faced):
    return torch.where(faced, 1.0, UNSEEN)


def made_up_camera(name):
    poses = torch.from_numpy(np.load(MADE_UP / f"{name}.pi4camera384.npy"))
    poses = torch.linalg.inv(poses[0]) @ poses
    return torch.cat([poses[:, :3, 0], poses[:, :3, 1], poses[:, :3, 3], torch.full((FRAMES, 1), float(np.load(MADE_UP / f"{name}.scene.npz")["intrinsics"][0, 0, 0] / 384))], -1)


# box: A made-up scene of basic shapes, the true shapes known, the ground last, at the size Pi4 sees it
def made_up(name):
    kept, (own_eyes, _, own_looks) = np.load(MADE_UP / f"{name}.scene.npz"), rays_of(made_up_camera(name).double())
    order, to_world = np.r_[1:len(kept["knobs"]), 0], torch.from_numpy(np.linalg.inv(kept["extrinsics"]))
    scale = (own_eyes * to_world[:, :3, 3]).sum() / to_world[:, :3, 3].square().sum()
    knobs, turns, shifts = (torch.from_numpy(kept[k][order]) for k in ("knobs", "turns", "shifts"))
    knobs[:, [0, 1, 2, 4]] *= scale
    if turns.dim() == 3:
        turns, shifts = turns[:, None].expand(-1, FRAMES, 3, 3), shifts[:, None].expand(-1, FRAMES, 3)
    shifts, eyes = shifts * scale, to_world[:, :3, 3] * scale
    huge = (knobs[:, :3] + 2 * knobs[:, 4:5]).norm(dim=-1) > HUGE * (shifts[:, 0] - eyes.mean(0)).norm(dim=-1)
    huge[-1] = True
    labels = torch.from_numpy(kept["labels"]).flatten().long()
    hit = torch.where(labels == 0, -1, (labels - 2) % len(order))
    frames, down, across = np.unravel_index(np.arange(len(hit)), (FRAMES, PATCHES, PATCHES))
    pixels = np.stack([(across + 0.5) / PATCHES * kept["hw"][1], (down + 0.5) / PATCHES * kept["hw"][0], np.ones(len(hit))], -1)
    rays = torch.from_numpy(np.einsum("nij,nj->ni", np.linalg.inv(kept["intrinsics"])[frames], pixels))
    places = torch.einsum("nij,nj->ni", to_world[frames, :3, :3], rays) * torch.from_numpy(kept["depths"]).flatten()[:, None] * scale + eyes[frames]
    truth = dict(knobs=knobs, turns=turns, shifts=shifts, up=turns[-1, 0, :, 2], floor=shifts[-1, 0] + turns[-1, 0, :, 2] * knobs[-1, 2] / 2, eyes=eyes, own_eyes=own_eyes, looks_off=to_world[:, :3, :3] @ own_looks.transpose(-1, -2),
                 hit_at=torch.einsum("nji,nj->ni", turns[hit, frames], places - shifts[hit, frames]))
    return {k: v.float() for k, v in truth.items()} | dict(focal=torch.tensor(float(kept["intrinsics"][0, 0, 0] / min(kept["hw"]) * SHORT_SIDE)), hit=hit, huge=huge, seen=torch.from_numpy(kept["seen"][:, order]))


# box: Each answer moved with its asked patch's camera to where that camera truly was, so Pi4's own camera error is not blamed on the patch
def by_true_camera(said, truth, asked):
    frames = asked // PATCHES ** 2
    off = truth["looks_off"][frames]
    moved = lambda at: (at - truth["own_eyes"][frames, None]) @ off.transpose(-1, -2) + truth["eyes"][frames, None]
    return replace(said, turns=off[:, None] @ said.turns, shifts=moved(said.shifts), votes=moved(said.votes))


def in_time(truth, body, at):
    return torch.einsum("ntij,nj->nti", truth["turns"][body], at) + truth["shifts"][body]


def patches_to_ask(truth, count):
    hit, bodies = truth["hit"], len(truth["turns"]) - 1
    seen = torch.bincount(hit + 1, minlength=bodies + 2)
    evenly = seen.float().clamp_min(1).rsqrt()[hit + 1] * ((hit >= 0) & (hit < bodies))
    on_bodies, on_floor = round(ON_BODIES * count), round(ON_FLOOR * count)
    on_sky = count - on_bodies - on_floor if (hit < 0).any() else 0
    asked = [(evenly, on_bodies), ((hit == bodies).float(), count - on_bodies - on_sky), ((hit < 0).float(), on_sky)]
    return torch.cat([torch.multinomial(weight, n, replacement=True) for weight, n in asked if n])


# box: While learning, a patch hears random others, some that see the same shape in other frames, every shape as often, and some just beside it in the picture; true shapes only choose who is heard
def patches_to_hear(truth, asked, seed):
    hit, on_shape = truth["hit"], asked[truth["hit"][asked] >= 0]
    seen = torch.bincount(hit[on_shape], minlength=len(truth["turns"]))[hit[on_shape]]
    some, frames = on_shape[torch.multinomial(1 / seen, MATES, replacement=True)], torch.arange(len(hit), device="cuda") // PATCHES ** 2
    mates = torch.multinomial((hit == hit[some, None]) * torch.where(frames == frames[some, None], 1e-6, 1.0), 1)[:, 0]
    some = on_shape[torch.randint(len(on_shape), (BESIDE,), device="cuda")]
    down, across = (some % PATCHES ** 2 // PATCHES, some % PATCHES)
    down, across = ((x + torch.randint(-REACH, REACH + 1, (BESIDE,), device="cuda")).clamp(0, PATCHES - 1) for x in (down, across))
    return torch.cat([any_patches(HEARD, seed), mates, frames[some] * PATCHES ** 2 + down * PATCHES + across])


def asked_places(truth, asked):
    each, frames = torch.arange(len(asked), device="cuda"), asked // PATCHES ** 2
    places = in_time(truth, truth["hit"][asked], truth["hit_at"][asked])
    return places, places[each, frames] - truth["eyes"][frames]


def quarter_turns():
    ways = [torch.eye(3)[list(order)] * torch.tensor(signs)[:, None] for order in itertools.permutations(range(3)) for signs in itertools.product((1.0, -1.0), repeat=3)]
    return torch.stack([way for way in ways if torch.linalg.det(way) > 0])


CUBE, WAYS = torch.tensor(list(itertools.product((-1.0, 0.0, 1.0), repeat=3))), quarter_turns()
OPPOSITE = [[(CUBE == torch.eye(3)[a] * s).all(-1).nonzero().item() for a in range(3)] for s in (1, -1)]
MOVED_TO = ((CUBE @ WAYS.transpose(-1, -2))[:, :, None] - CUBE).abs().sum(-1).argmin(-1)


# box: 27 marks on a shape's skin: its corners, the middles of its edges and faces, and its middle
def marks(knobs):
    wide, deep, high, _, dilate, taper, _, _ = knobs[:, None].unbind(-1)
    x, y, z = CUBE.to(knobs).unbind(-1)
    out = (taper - 1) * torch.minimum(wide, deep) / 2 * (z + 1) / 2 + dilate
    return bent(torch.stack([x * (wide / 2 + out), y * (deep / 2 + out), z * (high / 2 + dilate)], -1), knobs[:, None])


# box: The same solid can be written several ways (a box turned a quarter, a rod spun, a ball at any turn): take the nearest one
def paired_marks(said, true):
    knobs, ways = true.shapes.knobs[:, 0], WAYS.to(said.turns)
    wide, deep, high, roundness, dilate, taper, bend, _ = knobs.unbind(-1)
    straight, upright, flipped = bend.abs() < 1e-3, ways[:, 2, 2].abs() > 0.5, ways[:, 2, 2] < -0.5
    cube = (roundness < 0.01) & ((taper - 1).abs() < 0.01) & straight & no_hole(knobs)
    round_about = (roundness > 0.99) & ((wide - deep).abs() < 0.01 * (wide + 2 * dilate)) & straight
    ball = round_about & (knobs[:, :3].amax(-1) < 0.05 * dilate)
    same = cube[:, None] | upright & ~(flipped & (taper < 0.5)[:, None]) & (straight[:, None] | (ways[:, 0, 0].abs() > 0.5))
    ours = torch.einsum("qtij,qnj->qtni", said.turns, marks(said.shapes.knobs[:, 0])) + (said.shifts - true.shifts)[:, :, None]
    ours, theirs = ours @ true.turns, marks(knobs)[:, MOVED_TO.to(knobs.device)]
    with torch.no_grad():
        shared = torch.einsum("qgni,qtnj->qgij", theirs, ours - ours.mean(2, keepdim=True))
        angle = torch.atan2(shared[..., 0, 1] - shared[..., 1, 0], shared[..., 0, 0] + shared[..., 1, 1])
        cos, sin, none = angle.cos(), angle.sin(), torch.zeros_like(angle)
        spun = torch.stack([cos, -sin, none, sin, cos, none, none, none, none + 1], -1).unflatten(-1, (3, 3))
        spun = torch.where(ball[:, None, None, None], nearest_turn(shared), torch.where(round_about[:, None, None, None], spun, torch.eye(3, device=knobs.device)))
        theirs = theirs @ spun.transpose(-1, -2)
        way = ((ours - ours.mean(2, keepdim=True))[:, None] - (theirs - theirs.mean(2, keepdim=True))[:, :, None]).norm(dim=-1).mean((-1, -2)).where(same, torch.inf).argmin(-1)
    return ours, theirs[torch.arange(len(way), device=way.device), way], ways[way].diagonal(dim1=-2, dim2=-1)


# box: How many times too long or too short each side is, felt the same from any size
def lengths_off(ours, theirs):
    ours, theirs = ((x[..., OPPOSITE[0], :] - x[..., OPPOSITE[1], :]).square().sum(-1).clamp_min(1e-12).sqrt().log() for x in (ours, theirs))
    return (ours - theirs).abs()


def nearest_turn(shared):
    u, _, vh = torch.linalg.svd(shared.transpose(-1, -2))
    return torch.cat([u[..., :2], u[..., 2:] * torch.linalg.det(u @ vh)[..., None, None]], -1) @ vh


def true_answers(truth, asked):
    hit = truth["hit"][asked]
    return Answers(still_shapes(truth["knobs"][hit][:, None]), truth["turns"][hit], truth["shifts"][hit], truth["shifts"][hit], torch.zeros(len(hit), device="cuda"), hit[:, None].float() * SAME)


def sees_huge(truth, asked):
    hit = truth["hit"][asked]
    return (hit >= 0) & truth["huge"][hit]


def looked_at(truth, asked):
    hit, huge = truth["hit"][asked], sees_huge(truth, asked)
    anywhere = torch.multinomial((truth["hit"] == hit[:, None]).float(), SEEN_POINTS, replacement=True)
    at = torch.where(huge[:, None, None], truth["hit_at"][anywhere], truth["hit_at"][asked][:, None])
    return hit >= 0, huge, asked_places(truth, asked)[1], at, truth["eyes"][None].expand(len(asked), -1, -1), *watched(truth, hit)


# box: A mark is seen when any face of the shape it lies on ever faces the camera
def marks_faced(eyes, watching, theirs):
    cube, sides = CUBE.to(theirs), theirs[:, OPPOSITE[0]] - theirs[:, OPPOSITE[1]]
    return ever_faced(eyes, watching, theirs.repeat_interleave(3, 1), (cube[None, :, :, None] * sides[:, None]).flatten(1, 2)).view(-1, 27, 3).any(-1)


# box: A side's length is seen when both ends of any edge along it are seen
def lengths_seen(weight):
    cube = weight.view(-1, 3, 3, 3)
    return torch.stack([cube.select(a, 0).minimum(cube.select(a, 2)).flatten(1).amax(1) for a in (1, 2, 3)], -1)


# box: Each spot by the way out of the true shape there
def spots_faced(eyes, watching, at, true):
    at = at.detach().requires_grad_()
    with torch.enable_grad():
        out, = torch.autograd.grad(superfrustum(at, true.shapes.knobs).sum(), at)
    return ever_faced(eyes, watching, at.detach(), out)


# box: From the place its shape is given to the place a patch says by itself, as the true shape sees it
def own_off(said, true):
    return torch.einsum("qtji,qtj->qti", true.turns, said.votes - said.shifts)


# box: Loss in the made-up scenes: each patch's shape is pulled to the whole true shape it looks at, evenly by its place (along the look by the distance, sideways by its own size, a patch at least), its side lengths, its turn and its form; the ground and any wall too huge to be seen whole only by the skin the video sees, open in front and solid behind; the place all its patches say together is pulled, and the place each says by itself too
def pulls(said, truths, asked):
    true = Answers.together([true_answers(*one) for one in zip(truths, asked)])
    real, huge, line, at, eyes, own_eyes, watching = (torch.cat(x) for x in zip(*(looked_at(*one) for one in zip(truths, asked))))
    half, away = true.half_box(), line.norm(dim=-1)
    size, thin = 2 * half.norm(dim=-1), 2 * half.amin(-1)
    ours, theirs, ways = paired_marks(said, true)
    weight = weight_of(marks_faced(own_eyes, watching, theirs))
    share_of = weight / weight.sum(-1, keepdim=True)
    middle, true_middle = torch.einsum("qn,qtni->qti", share_of, ours), torch.einsum("qn,qni->qi", share_of, theirs)
    miss, look = middle - true_middle[:, None], F.normalize(torch.einsum("qtji,qtj->qti", true.turns, true.shifts - eyes), dim=-1)
    long = lambda x: (x.square().sum(-1) + 1e-12).sqrt().mean(-1)
    def place(miss):
        ahead = (miss * look).sum(-1, keepdim=True) * look
        return long(ahead / half.maximum(away[:, None])[:, None]), long(miss - ahead) / size.maximum(away / PATCHES)
    (placed, aside), (voted, voted_aside) = place(miss), place(miss + own_off(said, true))
    turned = (((ours - middle[:, :, None] - (theirs - true_middle[:, None])[:, None]).square().sum(-1) + 1e-12).sqrt().mean(1) * share_of).sum(-1) / size
    lengths = (lengths_off(ours[:, 0], theirs) * lengths_seen(weight)).mean(-1)
    with torch.no_grad():
        left = nearest_turn(torch.einsum("qn,qni,qnj->qij", share_of, theirs - true_middle[:, None], ours[:, 0] - middle[:, :1]))
        turn = left.transpose(-1, -2) @ true.turns[:, 0].transpose(-1, -2) @ said.turns[:, 0]
        shift = true_middle - torch.einsum("qij,qj->qi", turn, torch.einsum("qn,qni->qi", share_of, marks(said.shapes.knobs[:, 0])))
    (skin, on_skin), (true_skin, on_true) = said.shapes.surface(PULL_POINTS), true.shapes.surface(PULL_POINTS)
    inner, true_inner = said.in_box(PULL_POINTS), true.in_box(PULL_POINTS)
    held, true_held = superfrustum(inner, said.shapes.knobs) < 0, superfrustum(true_inner, true.shapes.knobs) < 0
    into_theirs = lambda at: at @ turn.transpose(-1, -2) + shift[:, None]
    spots = torch.cat([true_skin, into_theirs(skin), true_inner, into_theirs(inner)], 1)
    ok = weight_of(spots_faced(own_eyes, watching, spots, true)) * torch.cat([on_true, on_skin, true_held, held], 1)
    in_ours = lambda at: superfrustum((at - shift[:, None]) @ turn, said.shapes.knobs)
    in_theirs = lambda at: superfrustum(into_theirs(at), true.shapes.knobs)
    mean = lambda x, ok: (x * ok).sum(-1) / ok.sum(-1).clamp_min(1)
    on_true, on_skin, true_held, held = ok.split(PULL_POINTS, 1)
    formed = mean(in_ours(true_skin).abs(), on_true) + mean(in_theirs(skin).abs(), on_skin) + PULL_INSIDE * (mean(in_ours(true_inner).clamp_min(0), true_held) + mean(in_theirs(inner).clamp_min(0), held))
    frames, each = torch.randint(FRAMES, at.shape[:2], device="cuda"), torch.arange(len(at), device="cuda")[:, None]
    narrow = half.argmin(-1)
    front = true.turns[each, frames, :, narrow[:, None]] * at[each[:, 0], :, narrow].sign()[..., None]
    world = torch.einsum("qnij,qnj->qni", true.turns[each, frames], at) + true.shifts[each, frames]
    far = (world - eyes[each, frames]).norm(dim=-1)
    step = (UNDER * far).minimum(thin[:, None] / 2)[..., None]
    def skin_off(shifts):
        own = lambda ahead: superfrustum(torch.einsum("qnji,qnj->qni", said.turns[each, frames], world + ahead * step * front - shifts[each, frames]), said.shapes.knobs) / far
        return (own(0).abs() + (-own(1)).clamp_min(0) + own(-1).clamp_min(0)).mean(-1)
    kind = kinds_off(said.shapes.knobs[:, 0], true.shapes.knobs[:, 0], ways)
    whole = PULL_PLACE * placed + lengths + PULL_TURN * (aside + turned) + PULL_FORM * (formed / thin / PULL_SHARP).log1p() + PULL_KIND * kind
    alone, shape = torch.where(huge, PULL_PLACE * skin_off(said.shifts), whole), real & ~huge
    votes = torch.where(huge, PULL_PLACE * skin_off(said.votes), PULL_PLACE * voted + PULL_TURN * voted_aside)[real].mean()
    sure = F.smooth_l1_loss(said.off, torch.where(real, alone.detach(), SKY))
    return alone, alone.detach(), sure, dict(alone=alone[real].mean(), placed=placed[shape].mean(), aside=aside[shape].mean(), lengths=lengths[shape].mean(), turned=turned[shape].mean(), formed=(formed / thin)[shape].mean(), kind=kind[shape].mean(), huge=alone[huge].mean(), votes=votes, sure=sure)


def by_patches_seen(name, each, truth, bodies, middle=torch.mean):
    seen = torch.bincount(truth["hit"] + 1, minlength=len(truth["turns"]) + 1)[1:][bodies]
    return {f"{name}_{size}": middle(each[(seen >= low) & (seen < high)].float()) for size, (low, high) in SEEN_BY.items()}


def shared_room(one, two, count=2048):
    at, _ = places = [x.in_box(count) for x in (one, two)]
    held = [superfrustum(x, some.shapes.knobs) < 0 for x, some in zip(places, (one, two))]
    sizes = [8 * some.half_box().prod(-1) * ok.float().mean(-1) for some, ok in zip((one, two), held)]
    met = torch.stack([two.inside(at @ one.turns[:, t].transpose(-1, -2) + one.shifts[:, t, None], t) & held[0] for t in JOIN_FRAMES]).float().sum(-1).mean(0)
    both = met / held[0].sum(-1).clamp_min(1) * sizes[0]
    return both / (sum(sizes) - both).clamp_min(1e-9)


def as_seen_by(other, one, at):
    t = list(JOIN_FRAMES)
    return ((torch.einsum("qtij,qnj->qtni", one.turns[:, t], at) + (one.shifts - other.shifts)[:, t, None]) @ other.turns[:, t]).flatten(1, 2)


def by_side(off, ok, faced, size):
    return {f"{side}_side_off": (off.abs() * own).sum(-1) / own.sum(-1) / size for side, own in (("seen", ok & faced), ("unseen", ok & ~faced))}


# box: How far apart the two skins are where the video ever sees them and where it never does, as a share of the shape's size, for reading only
def sides_off(said, true, eyes, watching):
    (skin, on_skin), (true_skin, on_true) = (one.shapes.surface(PULL_POINTS) for one in (said, true))
    moved, times = as_seen_by(true, said, skin), lambda x: x.repeat(1, len(JOIN_FRAMES))
    off = torch.cat([superfrustum(as_seen_by(said, true, true_skin), said.shapes.knobs), superfrustum(moved, true.shapes.knobs)], 1)
    ok, faced = torch.cat([times(on_true), times(on_skin)], 1), torch.cat([times(spots_faced(eyes, watching, true_skin, true)), spots_faced(eyes, watching, moved, true)], 1)
    return by_side(off, ok, faced, 2 * true.half_box().norm(dim=-1))


# box: How far the skin said for the floor and the walls is from the true skin the video sees, as a share of the distance, for reading only
def huge_off(said, truth, asked):
    huge = sees_huge(truth, asked)
    said, asked = said.picked(huge), asked[huge]
    body, at, t = truth["hit"][asked], looked_at(truth, asked)[3], list(JOIN_FRAMES)
    world = torch.einsum("qtij,qnj->qtni", truth["turns"][body][:, t], at) + truth["shifts"][body][:, t, None]
    own = ((world - said.shifts[:, t, None]) @ said.turns[:, t]).flatten(1, 2)
    off = (superfrustum(own, said.shapes.knobs).abs() / (world - truth["eyes"][t][:, None]).norm(dim=-1).flatten(1)).mean(-1)
    floor = body == len(truth["turns"]) - 1
    return {f"{name}_{k}": v for name, own in (("floor", floor), ("wall", ~floor)) for k, v in (("off", off[own].nanmedian()), ("near", (off[own] < NEAR_SKIN).float().mean()))}


# box: How many shapes speak for the floor and for each wall seen well, one being right
def huge_speakers(truth, asked):
    seen, spoke = (torch.bincount(truth["hit"][x] + 1, minlength=len(truth["turns"]) + 1)[1:] for x in (slice(None), asked))
    walls = truth["huge"][:-1] & (seen[:-1] >= SEEN_BY["well"][0])
    return dict(floor_speakers=spoke[-1].float(), wall_speakers=spoke[:-1][walls].float().mean(), wall_alone=(spoke[:-1][walls] == 1).float().mean())


# box: What kind of form: round or square across, rounded edges, narrowing, bent, hollow
def kinds(knobs):
    wide, deep, high, roundness, dilate, taper, bend, hollow = knobs.unbind(-1)
    inner = torch.minimum(wide, deep) / 2
    ends = torch.stack([inner + dilate, taper * inner + dilate], -1)
    return (roundness * inner + dilate) / (inner + dilate), dilate / (torch.minimum(inner, high / 2) + dilate), (ends[..., 1] - ends[..., 0]) / ends.amax(-1), bend, hollow.where(~no_hole(knobs), 0)


def kinds_held(theirs, ways):
    roundness, rim, narrow, bend, hollow = kinds(theirs)
    return roundness, rim, narrow * ways[:, 2], bend * ways[:, 0], hollow


# box: Round or square, rounded edges, narrowing, bent and hollow are pulled straight to the true ones: a square's skin does not say it should be round
def kinds_off(ours, theirs, ways):
    return sum((one - other).abs() for one, other in zip((*kinds(ours)[:-1], ours[:, 7]), kinds_held(theirs, ways)))


def form_scores(ours, theirs, ways):
    off = {f"{name}_off": (one - other).abs().mean() for name, one, other in zip(("round", "rim", "narrow", "bend", "hollow"), kinds(ours), kinds_held(theirs, ways))}
    (round_ours, *ours, hollow_ours), (round_true, *theirs, hollow_true) = kinds(ours), kinds_held(theirs, ways)
    is_round, is_hollow = round_true > ROUND, hollow_true > HOLLOW
    right = ((round_ours > ROUND) == is_round) & ((hollow_ours > HOLLOW) == is_hollow)
    for one, other, most in zip(ours, theirs, (RIM_OFF, NARROW_OFF, BEND_OFF)):
        right &= (one - other).abs() < most
    return right, dict(round_as_square=(round_ours < ROUND)[is_round].float().mean(), square_as_round=(round_ours > ROUND)[~is_round].float().mean(), hollow_missed=(hollow_ours < HOLLOW)[is_hollow].float().mean(), **off)


def degrees(turn):
    return torch.rad2deg(((turn.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1).acos())


# box: APD of the spot each patch looks at, carried through every frame by the shape it says
def carried(said, truth, asked):
    each, t, (true, _) = torch.arange(len(asked), device="cuda"), asked // PATCHES ** 2, asked_places(truth, asked)
    spot = torch.einsum("qij,qi->qj", said.turns[each, t], true[each, t] - said.shifts[each, t])
    ours = torch.einsum("qtij,qj->qti", said.turns, spot) + said.shifts
    return torch.stack(within((ours - true).square().sum(-1), (true - truth["eyes"]).norm(dim=-1) / truth["focal"])).float().mean((0, 2))


# box: How far off each patch's shape is from the true one, for reading only
@torch.no_grad()
def errors(said, truth, asked, count=2048):
    hit = truth["hit"][asked]
    some = (hit >= 0) & ~truth["huge"][hit] & (truth["seen"].amax(0)[hit] > CLEARLY_SEEN)
    huge, said, asked = huge_off(said, truth, asked), said.picked(some), asked[some]
    true, (_, line) = true_answers(truth, asked), asked_places(truth, asked)
    overlap = shared_room(said, true, count)
    ours, theirs, ways = paired_marks(said, true)
    turned = nearest_turn(torch.einsum("qni,qtnj->qtij", theirs - theirs.mean(1, keepdim=True), ours - ours.mean(2, keepdim=True)))
    right, wrong = form_scores(said.shapes.knobs[:, 0], true.shapes.knobs[:, 0], ways)
    size = lengths_off(ours[:, 0], theirs).amax(-1)
    missed, each, t = ours.mean(2) - theirs.mean(1)[:, None], torch.arange(len(asked), device="cuda"), asked // PATCHES ** 2
    ray, away = torch.einsum("qij,qi->qj", true.turns[each, t], F.normalize(line, dim=-1)), line.norm(dim=-1)
    def place(missed):
        along = (missed[each, t] * ray).sum(-1)
        return dict(place_off=missed.norm(dim=-1).mean(1) / away, place_cm=100 * missed.norm(dim=-1).mean(1), place_along=along.abs() / away, place_aside=(missed[each, t] - along[:, None] * ray).norm(dim=-1) / away, jump_cm=100 * missed.diff(dim=1).norm(dim=-1).mean(1))
    at_true_place = shared_room(replace(said, shifts=said.shifts - torch.einsum("qtij,qtj->qti", true.turns, missed)), true, count)
    spun = degrees(turned[:, 1:] @ turned[:, :-1].transpose(-1, -2)).mean(1)
    off = dict(overlap=overlap) | place(missed) | {f"own_{k}": v for k, v in place(missed + own_off(said, true)).items()} | dict(size_off=size, turn_off=degrees(turned).mean(1), jump_degrees=spun) | sides_off(said, true, *watched(truth, hit[some]))
    groups = by_patches_seen("over_half", overlap > OVERLAPS, truth, hit[some]) | by_patches_seen("over_half_true_place", at_true_place > OVERLAPS, truth, hit[some]) | by_patches_seen("apd", carried(said, truth, asked), truth, hit[some]) | by_patches_seen("right_kind", right, truth, hit[some])
    for name, each in off.items():
        groups |= by_patches_seen(name, each, truth, hit[some], torch.nanmedian)
    return dict(over_half=(overlap > OVERLAPS).float().mean(), overlap_each=overlap.median()) | wrong | huge | groups


# box: Loss in the made-up scenes: codes near for patches that see the same true shape, far for all others
def same_loss(said, heard_code, truth, asked, heard):
    same = same_shape(said.code, torch.cat([said.code, heard_code]))
    true = truth["hit"][asked][:, None] == truth["hit"][torch.cat([asked, heard])]
    worst = lambda wrong: F.pad(wrong, (0, 1)).logsumexp(-1).mean()
    return worst(same.masked_fill(true, -torch.inf)) + worst((-same).masked_fill(~true, -torch.inf))


# box: How well patches tell same from other, and how far apart the answers of one true shape's patches are, beside how far they are from it, for reading only
@torch.no_grad()
def agreement(said, truth, asked):
    hit, bodies = truth["hit"][asked], len(truth["turns"]) - 1
    others = ~torch.eye(len(hit), dtype=torch.bool, device="cuda")
    true, told = (hit[:, None] == hit) & others, (same_shape(said.code, said.code) > 0) & others
    rows = (hit >= 0) & (hit < bodies) & (truth["seen"].amax(0)[hit] > CLEARLY_SEEN) & true.any(-1)
    true, told = true[rows], told[rows]
    right, mates = (told & true).sum(), said.picked(torch.multinomial(true.float(), 1)[:, 0])
    return dict(same_told=right / true.sum(), told_true=right / told.sum().clamp_min(1), members_overlap=shared_room(said.picked(rows), mates).median(), same_as_true=shared_room(said.picked(rows), true_answers(truth, asked[rows])).median())


def most_agreed(said, members):
    some = members[said.off[members].argsort()[:COMPARED]]
    one, two = torch.cartesian_prod(some, some).T
    return some[shared_room(said.picked(one), said.picked(two), 512).view(len(some), -1).mean(1).argmax()]


# box: Among the sure patches, those near the code most agree with are a set, the one its set agrees with most speaks and the rest fall silent, again and again; a set of too few patches says nothing
@torch.no_grad()
def joined(said):
    sure = (said.off < SUREST_WORST).nonzero()[:, 0]
    if not len(sure):
        return said.off.argmin()[None]
    same = torch.cat([same_shape(some, said.code[sure]) > 0 for some in said.code[sure].split(ASKED_SCORED)])
    agree, left, kept = same.sum(0), torch.ones_like(sure, dtype=torch.bool), []
    while agree.amax() >= FEWEST_SAY * len(said.off) / (FRAMES * PATCHES ** 2):
        gone = same[agree.argmax()] & left
        kept.append(most_agreed(said, sure[gone]))
        left &= ~gone
        agree = (agree - same[gone].sum(0)) * left
    return torch.stack(kept) if kept else said.off.argmin()[None]


# box: Lines of sight our shapes stand in the way of, and the share of the empty room along them they fill, for reading only
@torch.no_grad()
def blocked(said, truth, count=2048, along=32):
    asked = torch.randint(len(truth["hit"]), (count,), device="cuda")
    asked = asked[truth["hit"][asked] >= 0]
    _, line = asked_places(truth, asked)
    frames, shares = asked // PATCHES ** 2, SEEN_THROUGH * torch.rand(len(asked), along, 1, device="cuda")
    at, held = truth["eyes"][frames][:, None] + shares * line[:, None], torch.zeros(len(asked), along, dtype=torch.bool, device="cuda")
    for t in frames.unique().tolist():
        here = frames == t
        held[here] = said.inside(at[here].flatten(0, 1)[None], t).any(0).view(-1, along)
    return dict(sight_blocked=held.any(-1).float().mean(), air_filled=held.float().mean())


def true_shapes_found(said, truth, count=512):
    true = Answers(still_shapes(truth["knobs"][~truth["huge"], None]), truth["turns"][~truth["huge"]], truth["shifts"][~truth["huge"]], None, None, None)
    at = [one.in_box(count) for one in (said, true)]
    solid = [superfrustum(x, one.shapes.knobs) < 0 for x, one in zip(at, (said, true))]
    size = [8 * one.half_box().prod(-1) * s.float().mean(-1) for one, s in zip((said, true), solid)]
    theirs = [at[1] @ true.turns[:, t].transpose(-1, -2) + true.shifts[:, t, None] for t in JOIN_FRAMES]
    both = torch.stack([torch.stack([(said.inside(w[None], t) & s).float().sum(-1) / s.sum().clamp_min(1) for w, s in zip(there, solid[1])], 1) for t, there in zip(JOIN_FRAMES, theirs)]).mean(0) * size[1]
    overlap = both / (size[0][:, None] + size[1] - both).clamp_min(1e-9)
    clear = (truth["seen"].amax(0) > CLEARLY_SEEN)[~truth["huge"]]
    pairs = linear_sum_assignment(-(overlap > OVERLAPS).float().cpu() - 0.01 * overlap.cpu())
    found = torch.zeros(overlap.shape[1], dtype=torch.bool, device="cuda")
    found[pairs[1]] = overlap[pairs] > OVERLAPS
    return dict(shapes=torch.tensor(float(len(overlap))), true_clear=clear.sum().float(), clear_found=found[clear].float().mean(), said_real=found.sum() / max(len(overlap), 1), clear_best_overlap=F.pad(overlap, (0, 0, 0, 1)).amax(0)[clear].mean()) | by_patches_seen("found", found[clear], truth, (~truth["huge"]).nonzero()[:, 0][clear])


@torch.no_grad()
def scene_score(said, truth, asked):
    speak = joined(said)
    return true_shapes_found(said.picked(speak[~sees_huge(truth, asked[speak])]), truth) | huge_speakers(truth, asked[speak]) | blocked(said.picked(speak), truth)


# box: Each patch's errors as its own camera sees them, and in the one world all frames share
def patch_score(said, truth, asked):
    in_world = {f"{k}_in_world": v for k, v in errors(said, truth, asked).items() if k.startswith(("over_half", "place_off"))}
    return errors(by_true_camera(said, truth, asked), truth, asked) | in_world | agreement(said, truth, asked)


def keep(out, said, asked):
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(knobs=said.shapes.knobs.detach().cpu(), turns=said.turns.detach().cpu(), shifts=said.shifts.detach().cpu(), votes=said.votes.detach().cpu(), off=said.off.detach().cpu(), code=said.code.detach().cpu(), asked=asked.cpu()), out)


# box: The grade with no network: free numbers for each patch, to see the most the grade and the join can reach
def free(args):
    truth = to_gpu(Scenes([args.name])[0][2])
    asked = patches_to_ask(truth, args.asked)
    asked = asked[truth["hit"][asked] >= 0]
    _, line = asked_places(truth, asked)
    away, line = line.norm(dim=-1), (truth["eyes"][asked // PATCHES ** 2], F.normalize(line, dim=-1), torch.eye(3, device="cuda").expand(len(asked), 3, 3), truth["hit"][asked][:, None].float() * SAME)
    form, each_frame = torch.zeros(len(asked), FORM, device="cuda"), torch.zeros(len(asked), FRAMES, EACH_FRAME, device="cuda")
    worse = torch.arange(len(asked), device="cuda") % 2 > 0
    form[worse, :3] += 1.2 * torch.randn(worse.sum(), 3, device="cuda")
    form[:, 8] = (away / FIRST_DISTANCE).log() + torch.where(worse, 0.4, 0.1) * torch.randn(len(asked), device="cuda")
    each_frame[worse, :, :6] += torch.randn(worse.sum(), 1, 6, device="cuda")
    form.requires_grad_(), each_frame.requires_grad_()
    optimizer, started = torch.optim.Adam([form, each_frame], args.rate), time.time()
    for step in range(args.steps + 1):
        said = Answers.said(form, each_frame, *line)
        alone, worth, _, seen = pulls(said, [truth], [asked])
        if step % args.every == 0:
            said.off = worth
            print(f"step {step} {time.time() - started:.0f}s {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB plain start {alone[~worse].mean():.2f} worse start {alone[worse].mean():.2f} | " + printed(seen | errors(said, truth, asked) | agreement(said, truth, asked) | scene_score(said, truth, asked)), flush=True)
            keep(args.out / args.name / "answers.pt", said, asked)
        optimizer.zero_grad()
        alone.sum().backward()
        if not (form.grad.isfinite().all() and each_frame.grad.isfinite().all()):
            raise ValueError(f"step {step}: a gradient that is not finite")
        optimizer.param_groups[0]["lr"] = args.rate * rate_share(step, args.steps + 1)
        optimizer.step()


# box: The middle and spread of each channel of Pi4's notes, over block scenes and MOVi clips, half each
def spread(args):
    totals = []
    for folder in (MADE_UP, MOVI):
        kept = sorted(folder.glob("*.pi4motion384.npy"))
        notes = [torch.from_numpy(np.load(path)[::6].astype(np.float32)).flatten(0, -2) for path in kept[::max(1, len(kept) // 50)]]
        totals += [torch.stack([torch.stack([n.mean(0), n.square().mean(0)]) for n in notes]).mean(0)]
    middle, square = torch.stack(totals).mean(0)
    np.savez(NOTES_SPREAD, notes_middle=middle, notes_spread=(square - middle ** 2).sqrt())


def any_patches(count, seed):
    return torch.randperm(FRAMES * PATCHES ** 2, generator=torch.Generator().manual_seed(seed))[:count].cuda()


def answers_of(model, notes, camera, asked):
    with torch.no_grad():
        return model(notes[None].cuda(), camera[None].cuda(), any_patches(HEARD_SCORED, 1)[None], asked[None])[0][0]


# box: Every patch of every frame is asked and joined on some scenes; each patch's own errors, on a fixed random share, on all of them
def scores(model, names, out, step, kept=1, joins=5):
    rows, some = [], any_patches(ASKED_SCORED, 0)
    for i, (notes, camera, truth) in enumerate(DataLoader(Scenes(names), batch_size=None, num_workers=min(4, len(names)))):
        truth, every = to_gpu(truth), i < joins
        asked = torch.arange(FRAMES * PATCHES ** 2, device="cuda")
        said = answers_of(model, notes, camera, asked)
        if i < kept:
            keep(out / names[i] / f"answers{step}.pt", said, asked)
        by_mean = patch_score(said.placed_together(len(asked), torch.ones(len(asked), FRAMES, device="cuda")).picked(some), truth, some)
        rows.append(patch_score(said.picked(some), truth, some) | {f"mean_{k}": by_mean[k] for k in by_mean if k.startswith(("over_half", "place_off")) and k.endswith(("small", "middle", "big"))} | (scene_score(said, truth, asked) if every else {}))
    return {k: torch.stack([r[k].float().cpu() for r in rows if k in r]).nanmean() for k in rows[0]}


def size_and_turn(found):
    return found["size_off_well"].item() + found["turn_off_well"].item() / TURN_UNTAUGHT


# box: Nothing learned: the shapes it never trained on are as wrong as an untrained model's (about 2), or neither these nor the training ones get better
def untaught(seen, unseen):
    still = lambda reads: min(reads[-2:]) > MOVES * min(reads[:-2])
    return not unseen[-1] < UNTAUGHT or still(seen) and still(unseen)


def flat(trend):
    return len(trend) > FLAT_AFTER and max(trend) > OFF_GROUND and max(trend[-FLAT_OVER:]) < max(trend[:-FLAT_OVER]) + FLAT_RISE


# box: Nothing gained by saying the place together: no nearer than the plain mean of the same votes, and neither got nearer over the last three reads
def together_no_better(shared, mean):
    still = lambda reads: len(reads) > 3 and min(reads[-3:]) >= min(reads[:-3])
    return shared[-1] >= mean[-1] and still(shared) and still(mean)


def train(args):
    print(vars(args) | {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, tuple, dict))}, flush=True)
    names = [args.name] if args.name else [f"b{i:06d}" for i in range(args.blocks)]
    held_out = [f"b{args.held_from + i:06d}" for i in range(args.held_out)]
    model, started, first, begun, sides = PatchShapes(args.rounds).cuda(), time.time(), 0, 0, ([], [])
    optimizer, averaged = torch.optim.AdamW(model.parameters(), args.rate, weight_decay=0), AveragedModel(model, multi_avg_fn=average_in)
    if args.resume:
        kept = torch.load(args.out / "step.pt")
        model.load_state_dict(kept["model"]), averaged.load_state_dict(kept["averaged"]), optimizer.load_state_dict(kept["optimizer"])
        first, sides = kept["step"], kept["sides"]
        if args.more:
            begun, args.steps = first, first + args.more
        else:
            begun, args.steps, args.fall = kept["begun"], kept["steps"], kept["fall"]
    with ThreadPoolExecutor(args.workers) as pool:
        notes, cameras, truths = zip(*pool.map(Scenes(names).__getitem__, range(len(names))))
    notes, cameras, truths = [note.cuda() if len(names) <= NOTES_ON_CARD else note.pin_memory() for note in notes], torch.stack(cameras).cuda(), [to_gpu(truth) for truth in truths]
    order, end, trend, shared, mean = shuffled_forever(len(names)), args.steps, [], [], []
    print(f"{len(names)} scenes in memory {time.time() - started:.0f}s", flush=True)
    for step in itertools.count(first):
        if args.hours and step == TIMED[0]:
            timed = time.time()
        if args.hours and step == TIMED[1]:
            end = args.steps = int(args.hours * 3600 * (TIMED[1] - TIMED[0]) / (time.time() - timed))
            args.fall = end // 10
            print(f"step {step} {args.hours} hours hold {end} steps, the rate falls over the last {args.fall}", flush=True)
        if (step > first or args.more) and step % (args.every if step <= OFTEN else args.later or args.every) == 0 or step == end:
            found = scores(averaged, names[:args.scored], args.out, step, joins=args.scored)
            sides[0].append(size_and_turn(found))
            print(f"step {step} trained on " + printed(found) + f" {time.time() - started:.0f}s", flush=True)
            if held_out:
                found = scores(averaged, held_out, args.out, step, args.held_out if step == end else 1)
                sides[1].append(size_and_turn(found))
                print(f"step {step} held out " + printed(found) + f" {time.time() - started:.0f}s", flush=True)
            by_size = [found[f"over_half_{size}"].item() for size in ("small", "middle", "big")]
            trend.append(sum(by_size) / len(by_size))
            if args.stop and (min(by_size) > FITTED or flat(trend)):
                end = min(end, step + (args.fall if args.steady else 0))
            for reads, whose in ((shared, ""), (mean, "mean_")):
                reads.append(sum(found[f"{whose}place_off_{size}"].item() for size in ("small", "middle", "big")) / 3)
            if args.together and together_no_better(shared, mean):
                print(f"step {step} stopped, the shared place {shared} is no nearer than the plain mean {mean}", flush=True)
                end = step
            if step == args.taught_by and untaught(*sides):
                print(f"step {step} stopped, nothing learned: size and turn on training {sides[0]} held out {sides[1]}", flush=True)
                end = step
            torch.save(dict(averaged=averaged.state_dict()), args.out / f"weights{step}.pt")
            torch.save(dict(step=step, begun=begun, steps=args.steps, fall=args.fall, sides=sides, model=model.state_dict(), averaged=averaged.state_dict(), optimizer=optimizer.state_dict()), args.out / "step.pt")
        if step == end:
            break
        made = []
        optimizer.zero_grad()
        for part in range(args.parts):
            some = list(itertools.islice(order, args.batch))
            shown = [truths[i] for i in some]
            asked = torch.stack([patches_to_ask(truth, args.asked) for truth in shown])
            heard = torch.stack([patches_to_hear(*one, args.batch * (args.parts * step + part) + i) for i, one in enumerate(zip(shown, asked))])
            answers, codes = model(torch.stack([notes[i].cuda(non_blocking=True) for i in some]), cameras[some], heard, asked)
            placed = Answers.together([by_true_camera(*one) for one in zip(answers, shown, asked)])
            seen = pulls(placed, shown, asked)[3] | dict(same=torch.stack([same_loss(*one) for one in zip(answers, codes, shown, asked, heard)]).mean())
            ((seen["alone"] + seen["votes"] + seen["sure"] + seen["same"]) / args.parts).backward()
            made.append({k: v.detach() for k, v in seen.items()})
        size = nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = args.rate * min(1, (step + 1 - begun) / args.warm) * rate_share(step - begun, end + 1 - begun, args.steady) * min(1, (end - step) / args.fall)
        optimizer.step()
        averaged.update_parameters(model)
        if step % 50 == 0 or step - first in (10, 25):
            print(f"step {step} {time.time() - started:.0f}s {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB grad {size:.1f} " + printed({k: torch.stack([m[k] for m in made]).mean() for k in made[0]}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("does", choices=("free", "spread", "train"))
    p.add_argument("--name")
    p.add_argument("--blocks", type=int, default=0)
    p.add_argument("--held-out", type=int, default=0)
    p.add_argument("--held-from", type=int, default=900_000)
    p.add_argument("--scored", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--more", type=int)
    p.add_argument("--steady", action="store_true")
    p.add_argument("--stop", action="store_true")
    p.add_argument("--hours", type=float)
    p.add_argument("--later", type=int)
    p.add_argument("--taught-by", type=int)
    p.add_argument("--together", action="store_true")
    p.add_argument("--fall", type=int, default=1)
    p.add_argument("--warm", type=int, default=1)
    p.add_argument("--rounds", type=int, default=BLOCKS)
    p.add_argument("--asked", type=int, default=ASKED)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--every", type=int, default=250)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--rate", type=float, default=RATE)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.manual_seed(0)
    dict(free=free, spread=spread, train=train)[args.does](args)


if __name__ == "__main__":
    main()
