import argparse
import itertools
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.optim.swa_utils import AveragedModel
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

from genpoint3d.evaluate.score import SHORT_SIDE, within
from genpoint3d.model import list_reader
from genpoint3d.model.data import MOVI
from genpoint3d.model.shape_slots import FRAMES, HEADS, METRES, NOTE, PATCHES, PI4_METRES, SIZE, WIDTH, Shapes, average_in, half_width, printed, rate_share, shuffled_forever, squashed, superfrustum, to_gpu, turn_from_6d

BLOCKS, BANDS = 2, 6
ASKED, ASKED_SCORED = 256, 1024
ON_BODIES, ON_FLOOR = 0.75, 0.15
SKY = 6.0
SUREST_WORST, JOIN_FRAMES = 1.0, (0, 8, 16, 23)
SEEN_BY = dict(well=(12, math.inf), small=(0, 12), middle=(12, 101), big=(101, math.inf))
HEARD, MATES, BESIDE, REACH, HEARD_SCORED = 256, 192, 64, 2, 1024
POOLS, CODE, SAME, FEWEST_SAY, COMPARED, SUREST = 2, 16, 8.0, 2, 32, 8
PULL_PLACE, PULL_ASIDE, PULL_SIZE, PULL_FORM, PULL_LIST, SEEN_POINTS, SPOTS, UNDER, HUGE = 5.0, 3.0, 1.0, 5.0, 1.0, 32, 128, 0.02, 1.4
TURNED = dict(little=(0, 6), some=(6, 25), far=(25, 181))
NEAR_SKIN, SEEN_THROUGH, UNSEEN = 0.02, 0.95, 0.25
MADE_UP, CLEARLY_SEEN, OVERLAPS = MOVI.parent / "blocks384", 60, 0.5
NOTES_SPREAD = Path(__file__).with_name("pi4_notes.npz")
RATE, FIRST_DISTANCE, FIRST_SIZE = 1e-3, 8.0, 0.15
NOTES_ON_CARD, STARTER, KEPT_PULL = 50, 1 / 3, 0.1
SIZE_RANGE, START_KNOBS, START_TURN = 8.0, (0, 0, 0, 0, -0.95, 0, 0, -0.89), (1, 0, 0, 0, 1, 0)
FORM, EACH_FRAME, LEAST = 11, 9, 0.002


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


# box: What each asked patch says: the list, size and place of its shape, or a slab for the floor and the huge walls, and how sure it is
@dataclass
class Answers:
    slabs: Shapes
    slab_turns: torch.Tensor
    is_slab: torch.Tensor
    lists: torch.Tensor
    sizes: torch.Tensor
    shifts: torch.Tensor
    votes: torch.Tensor
    off: torch.Tensor
    code: torch.Tensor

    @classmethod
    def said(cls, form, each_frame, eyes, rays, looks, code):
        distance = FIRST_DISTANCE * form[:, 8].exp()
        slabs = still_shapes(knobs_from(form[:, None, :8] + form.new_tensor(START_KNOBS))).scaled((distance / METRES)[:, None, None])
        votes = (eyes + rays * distance[:, None])[:, None] + each_frame[..., 6:] @ looks.transpose(-1, -2) * distance[:, None, None]
        return cls(slabs, looks[:, None] @ turn_from_6d(each_frame[..., :6] + form.new_tensor(START_TURN)), form[:, 10], None, None, votes, votes, form[:, 9], code)

    @classmethod
    def together(cls, parts):
        knobs = torch.cat([one.slabs.knobs for one in parts])
        return cls(still_shapes(knobs), *(torch.cat([getattr(one, f.name) for one in parts]) for f in fields(cls)[1:]))

    def picked(self, some):
        return Answers(self.slabs.picked(some), *(getattr(self, f.name)[some] for f in fields(self)[1:]))

    # box: A still shape's list stands in the first camera's axes, so only a slab has a turn
    @property
    def turns(self):
        return torch.where(self.is_slab[:, None, None, None] > 0, self.slab_turns, torch.eye(3, device=self.shifts.device))

    def distance(self, at):
        flat, out = self.is_slab > 0, at.new_empty(at.shape[:2])
        out[flat] = superfrustum(at[flat], self.slabs.knobs[flat])
        out[~flat] = list_reader.distance(self.lists[~flat], at[~flat] / self.sizes[~flat, None, None]) * self.sizes[~flat, None]
        return out

    def distance_from(self, world, t):
        return self.distance((world - self.shifts[:, t, None]) @ self.turns[:, t])

    def half_box(self):
        wide, deep, high, _, dilate, taper, bend, _ = self.slabs.knobs[:, 0].unbind(-1)
        return torch.stack([wide * taper.clamp_min(1) / 2 + bend.abs() * high / 2, deep * taper.clamp_min(1) / 2, high / 2], -1) + dilate[:, None]

    # box: Spots spread evenly over a little room that holds the whole shape, and how big that room is
    def spots(self, count):
        flat, half = self.is_slab > 0, self.half_box()
        at, room = (torch.rand(len(flat), count, 3, device=flat.device) * 2 - 1) * half[:, None], 8 * half.prod(-1)
        held, share = list_reader.spots_in(self.lists[~flat], count)
        at[~flat], room[~flat] = held * self.sizes[~flat, None, None], share * self.sizes[~flat] ** 3
        return at, room


# box: Said by all a shape's patches together: the mean of what each says, weighed by the chance it is the same shape times a learned trust
def gathered(codes, others, trust, told):
    told, shared = (trust[..., None] * told).flatten(1), []
    for some in codes.split(ASKED_SCORED):
        mates = same_shape(some, others).sigmoid()
        shared.append((mates @ told).unflatten(1, (trust.shape[1], -1)) / (mates @ trust)[..., None])
    return torch.cat(shared)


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
    def __init__(self, length, rounds=BLOCKS):
        super().__init__()
        for name, kept in np.load(NOTES_SPREAD).items():
            self.register_buffer(name, torch.from_numpy(kept))
        self.register_buffer("list_middle", torch.zeros(length)), self.register_buffer("list_spread", torch.ones(length))
        self.note, self.line = nn.Linear(NOTE, WIDTH), nn.Sequential(nn.Linear(6 * (1 + 2 * BANDS) + 9, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.asked_note, self.asked_line, self.asked_frame, self.frame = nn.Linear(NOTE, WIDTH), nn.Linear(WIDTH, WIDTH), nn.Embedding(FRAMES, WIDTH), nn.Embedding(FRAMES, WIDTH)
        self.blocks = nn.ModuleList(PatchBlock() for _ in range(rounds))
        self.done, self.code = nn.LayerNorm(WIDTH), nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, CODE))
        self.form, self.each_frame = (nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, out)) for out in (FORM, EACH_FRAME))
        self.trust_code, self.trust_form = nn.Linear(WIDTH, 1), nn.Linear(WIDTH, 1)
        self.trust_place, self.code_line, self.said_line = nn.Linear(WIDTH, 1), nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH)
        self.list = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, length + 1))
        for last, spread in ((self.form[-1], 1e-3), (self.each_frame[-1], 1e-3), (self.list[-1], 1e-3), (self.trust_code, 0), (self.trust_form, 0), (self.trust_place, 0)):
            nn.init.zeros_(last.bias)
            nn.init.normal_(last.weight, std=spread)

    def rounds(self, start, line, notes, heard_code=None, told=None):
        x, said = start[:, None] + self.frame.weight[None, :, None], []
        same = torch.full((*start.shape[:2], (start if heard_code is None else heard_code).shape[1]), SAME, device=x.device)
        for i, block in enumerate(self.blocks):
            if i == len(self.blocks) - min(POOLS, len(self.blocks) - 1):
                with torch.autocast("cuda", enabled=False):
                    code = self.code(trusted(self.trust_code, x.float()) + self.code_line(line.float()))
                    same = same_shape(code, code if heard_code is None else heard_code)
            x, own = block(x, notes[i], same, told and told[i])
            said.append(own)
        return self.done(x).float() + self.said_line(line)[:, None].float(), code, said

    # box: The patches of one shape put their notes together, each knowing where its camera looks, and say one list and one size
    def lists_said(self, count, code, trust, x, far):
        far = far[:, None, None].expand(-1, FRAMES, 1)
        note = (trust[..., None] * torch.cat([x, far], -1)).sum(1, keepdim=True) / trust.sum(1, keepdim=True)[..., None]
        note = gathered(code[:count], code, trust.sum(1, keepdim=True), note)[:, 0]
        said = self.list(note[:, :-1])
        return self.list_middle + self.list_spread * said[:, :-1], FIRST_SIZE * FIRST_DISTANCE * (note[:, -1] + said[:, -1]).exp()

    def forward(self, notes, camera, heard, asked):
        clips, notes = torch.arange(len(asked), device=asked.device)[:, None], (notes.float() - self.notes_middle) / self.notes_spread
        eyes, rays, looks = rays_of(camera)
        with torch.autocast("cuda", torch.bfloat16):
            lines = self.line(torch.cat([waves(torch.cat([rays, (eyes / METRES)[:, :, None].expand_as(rays)], -1)), looks.flatten(-2)[:, :, None].expand(-1, -1, rays.shape[2], -1)], -1))
            keys = self.note(notes.unflatten(1, (FRAMES, -1))) + lines
            keys = [block.read(keys).chunk(2, -1) for block in self.blocks]
            line_of = lambda some: lines.flatten(1, 2)[clips, some]
            start = lambda some: (self.asked_note(notes[clips, some]) + self.asked_line(line_of(some)) + self.asked_frame(some // PATCHES ** 2), line_of(some))
            *own, said = self.rounds(*start(heard), keys)
            x, code = (torch.cat(one, -2) for one in zip(*(self.rounds(*start(some), keys, own[1], said)[:2] for some in asked.split(ASKED_SCORED, 1)), own))
        every = torch.cat([asked, heard], 1)
        frames = every // PATCHES ** 2
        lines_said = eyes[clips, frames], rays.flatten(1, 2)[clips, every], looks[clips, frames]
        trust = self.trust_place(x)[..., 0].transpose(1, 2).sigmoid()
        said = []
        for form, each_frame, copies, sure, *line in zip(self.form(trusted(self.trust_form, x)), self.each_frame(x).transpose(1, 2), x.transpose(1, 2), trust, *lines_said, code):
            votes, count = Answers.said(form, each_frame, *line), asked.shape[1]
            lists, sizes = self.lists_said(count, votes.code, sure, copies, form[:, 8])
            said.append(replace(votes, lists=lists, sizes=sizes, shifts=gathered(votes.code[:count], votes.code, sure, votes.votes)))
        return [one.picked(slice(asked.shape[1])) for one in said], own[1]


def kept_model(path):
    kept = {k.removeprefix("module."): v for k, v in torch.load(path, map_location="cpu")["averaged"].items() if k != "n_averaged"}
    model = PatchShapes(len(kept["list_middle"]), len({k.split(".")[1] for k in kept if k.startswith("blocks.")})).cuda()
    model.load_state_dict(kept)
    return model


# box: The true scene, for grading only
@dataclass
class Scenes(Dataset):
    names: list

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name, truth = self.names[i], made_up(self.names[i])
        return torch.from_numpy(np.load(MADE_UP / f"{name}.pi4motion384.npy")).flatten(0, 2), made_up_camera(name), truth | made_up_lists(name, truth)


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
    truth = dict(knobs=knobs, turns=turns, shifts=shifts, up=turns[-1, 0, :, 2], floor=shifts[-1, 0] + turns[-1, 0, :, 2] * knobs[-1, 2] / 2, eyes=eyes, own_eyes=own_eyes, looks_off=to_world[:, :3, :3] @ own_looks.transpose(-1, -2), turned=degrees(own_looks[0].T @ own_looks), scale=scale,
                 hit_at=torch.einsum("nji,nj->ni", turns[hit, frames], places - shifts[hit, frames]))
    assert np.allclose(kept["extrinsics"][0], np.eye(4)[:len(kept["extrinsics"][0])], atol=1e-4)
    return {k: v.float() for k, v in truth.items()} | dict(focal=torch.tensor(float(kept["intrinsics"][0, 0, 0] / min(kept["hw"]) * SHORT_SIDE)), hit=hit, huge=huge, seen=torch.from_numpy(kept["seen"][:, order]))


# box: The true list of each shape, its place, its size and spots around it with how far its skin truly is, for the loss only; the floor and the huge walls have none
def made_up_lists(name, truth):
    kept = np.load(MADE_UP / f"{name}.lists.npz")
    of = torch.from_numpy(np.roll(kept["of"], -1)).long()
    assert (of[truth["hit"][truth["hit"] >= 0].unique()] >= 0).eq(~truth["huge"][truth["hit"][truth["hit"] >= 0].unique()]).all()
    lists, middle, size, spots, faced = (torch.from_numpy(kept[k])[of.clamp_min(0)] for k in ("lists", "middle", "size", "spots", "faced"))
    return dict(lists=lists, middle=middle * truth["scale"], sizes=size * truth["scale"], spots=spots, faced=faced, listed=of >= 0)


# box: Each place moved with its asked patch's camera to where that camera truly was, so Pi4's own camera error is not blamed on the patch; a list is not turned, since all patches say it in the first camera's axes
def by_true_camera(said, truth, asked):
    frames = asked // PATCHES ** 2
    off = truth["looks_off"][frames]
    moved = lambda at: (at - truth["own_eyes"][frames, None]) @ off.transpose(-1, -2) + truth["eyes"][frames, None]
    return replace(said, slab_turns=off[:, None] @ said.slab_turns, shifts=moved(said.shifts), votes=moved(said.votes))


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


def knobs_as_answers(truth, some, code):
    return Answers(still_shapes(truth["knobs"][some][:, None]), truth["turns"][some], torch.ones(len(some), device="cuda"), truth["lists"][some], truth["sizes"][some], truth["shifts"][some], truth["shifts"][some], torch.zeros(len(some), device="cuda"), code)


def true_answers(truth, asked):
    hit = truth["hit"][asked]
    return knobs_as_answers(truth, hit, hit[:, None].float() * SAME)


def sees_huge(truth, asked):
    hit = truth["hit"][asked]
    return (hit >= 0) & truth["huge"][hit]


def looked_at(truth, asked):
    hit, huge = truth["hit"][asked], sees_huge(truth, asked)
    anywhere = torch.multinomial((truth["hit"] == hit[:, None]).float(), SEEN_POINTS, replacement=True)
    at = torch.where(huge[:, None, None], truth["hit_at"][anywhere], truth["hit_at"][asked][:, None])
    return hit >= 0, huge, asked_places(truth, asked)[1], at, truth["eyes"][None].expand(len(asked), -1, -1)


def length(x):
    return (x.square().sum(-1) + 1e-12).sqrt()


# box: How far the said list is from the true distances at spots around the true shape, those by a side the video never sees counting a quarter
def list_off(lists, truth, body):
    some = torch.randint(truth["spots"].shape[1], (len(body), SPOTS), device="cuda")
    spots, faced = truth["spots"][body[:, None], some].float(), truth["faced"][body[:, None], some]
    with torch.autocast("cuda", torch.bfloat16):
        said = checkpoint(list_reader.frozen(), lists, spots[..., :3], use_reentrant=False)
    return list_reader.off_by(said, spots[..., 3]), faced


# box: Loss in the made-up scenes: each patch's shape is pulled to the true shape it looks at, evenly by its place (along the look by the distance, sideways by its own size, a patch at least), its size and the distances its list says; the ground and any wall too huge to be seen whole say a slab, graded only by the skin the video sees, open in front and solid behind; the place all its patches say together is pulled, and the place each says by itself too
def pulls(said, truths, asked):
    true = Answers.together([true_answers(*one) for one in zip(truths, asked)])
    real, huge, line, at, eyes = (torch.cat(x) for x in zip(*(looked_at(*one) for one in zip(truths, asked))))
    middle = torch.cat([truth["middle"][truth["hit"][own]] for truth, own in zip(truths, asked)])
    half, away, look = true.half_box(), line.norm(dim=-1), F.normalize(middle[:, None] - eyes, dim=-1)
    def place(miss):
        ahead = (miss * look).sum(-1, keepdim=True) * look
        return length(ahead).mean(-1) / away.maximum(true.sizes), length(miss - ahead).mean(-1) / (2 * true.sizes).maximum(away / PATCHES)
    (placed, aside), (voted, voted_aside) = place(said.shifts - middle[:, None]), place(said.votes - middle[:, None])
    off, faced = (torch.cat(x) for x in zip(*(list_off(own, truth, truth["hit"][some]) for own, truth, some in zip(said.lists.split([len(x) for x in asked]), truths, asked))))
    formed, sized = (off * weight_of(faced)).sum(-1) / weight_of(faced).sum(-1), (said.sizes / true.sizes).log().abs()
    frames, each = torch.randint(FRAMES, at.shape[:2], device="cuda"), torch.arange(len(at), device="cuda")[:, None]
    thin, narrow = 2 * half.amin(-1), half.argmin(-1)
    front = true.slab_turns[each, frames, :, narrow[:, None]] * at[each[:, 0], :, narrow].sign()[..., None]
    world = torch.einsum("qnij,qnj->qni", true.slab_turns[each, frames], at) + true.shifts[each, frames]
    far = (world - eyes[each, frames]).norm(dim=-1)
    step = (UNDER * far).minimum(thin[:, None] / 2)[..., None]
    def skin_off(shifts):
        own = lambda ahead: superfrustum(torch.einsum("qnji,qnj->qni", said.slab_turns[each, frames], world + ahead * step * front - shifts[each, frames]), said.slabs.knobs) / far
        return (own(0).abs() + (-own(1)).clamp_min(0) + own(-1).clamp_min(0)).mean(-1)
    alone, shape = torch.where(huge, PULL_PLACE * skin_off(said.shifts), PULL_PLACE * placed + PULL_ASIDE * aside + PULL_SIZE * sized + PULL_FORM * formed), real & ~huge
    votes = torch.where(huge, PULL_PLACE * skin_off(said.votes), PULL_PLACE * voted + PULL_ASIDE * voted_aside)[real].mean()
    listed = PULL_LIST * (said.lists - true.lists)[shape].abs().mean() / true.lists[shape].std()
    sure = F.smooth_l1_loss(said.off, torch.where(real, alone.detach(), SKY))
    slab = F.binary_cross_entropy_with_logits(said.is_slab[real], huge[real].float())
    return alone, alone.detach(), dict(alone=alone[real].mean(), placed=placed[shape].mean(), aside=aside[shape].mean(), sized=sized[shape].mean(), formed=formed[shape].mean(), listed=listed, huge=alone[huge].mean(), votes=votes, sure=sure, slab=slab)


def by_patches_seen(name, each, truth, bodies, middle=torch.mean):
    seen = torch.bincount(truth["hit"] + 1, minlength=len(truth["turns"]) + 1)[1:][bodies]
    return {f"{name}_{size}": middle(each[(seen >= low) & (seen < high)].float()) for size, (low, high) in SEEN_BY.items()}


def shared_room(one, two, count=512):
    at, rooms = zip(*(x.spots(count) for x in (one, two)))
    held = [some.distance(x) < 0 for x, some in zip(at, (one, two))]
    sizes = [room * ok.float().mean(-1) for room, ok in zip(rooms, held)]
    met = torch.stack([(two.distance_from(at[0] @ one.turns[:, t].transpose(-1, -2) + one.shifts[:, t, None], t) < 0) & held[0] for t in JOIN_FRAMES]).float().sum(-1).mean(0)
    both = met / held[0].sum(-1).clamp_min(1) * sizes[0]
    return both / (sum(sizes) - both).clamp_min(1e-9)


# box: How far the skin said for the floor and the walls is from the true skin the video sees, as a share of the distance, for reading only
def huge_off(said, truth, asked):
    huge = sees_huge(truth, asked)
    said, asked = said.picked(huge), asked[huge]
    body, at, t = truth["hit"][asked], looked_at(truth, asked)[3], list(JOIN_FRAMES)
    world = torch.einsum("qtij,qnj->qtni", truth["turns"][body][:, t], at) + truth["shifts"][body][:, t, None]
    off = (said.distance(((world - said.shifts[:, t, None]) @ said.turns[:, t]).flatten(1, 2)).abs() / (world - truth["eyes"][t][:, None]).norm(dim=-1).flatten(1)).mean(-1)
    floor = body == len(truth["turns"]) - 1
    return {f"{name}_{k}": v for name, own in (("floor", floor), ("wall", ~floor)) for k, v in (("off", off[own].nanmedian()), ("near", (off[own] < NEAR_SKIN).float().mean()))}


# box: How many shapes speak for the floor and for each wall seen well, one being right
def huge_speakers(truth, asked):
    seen, spoke = (torch.bincount(truth["hit"][x] + 1, minlength=len(truth["turns"]) + 1)[1:] for x in (slice(None), asked))
    walls = truth["huge"][:-1] & (seen[:-1] >= SEEN_BY["well"][0])
    return dict(floor_speakers=spoke[-1].float(), wall_speakers=spoke[:-1][walls].float().mean(), wall_alone=(spoke[:-1][walls] == 1).float().mean())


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
def errors(said, truth, asked):
    hit = truth["hit"][asked]
    some = (hit >= 0) & ~truth["huge"][hit] & (truth["seen"].amax(0)[hit] > CLEARLY_SEEN)
    huge, said, asked, hit = huge_off(said, truth, asked), said.picked(some), asked[some], hit[some]
    true, middle, (_, line) = true_answers(truth, asked), truth["middle"][hit][:, None], asked_places(truth, asked)
    overlap = shared_room(said, true)
    each, t, ray, away = torch.arange(len(asked), device="cuda"), asked // PATCHES ** 2, F.normalize(line, dim=-1), line.norm(dim=-1)
    def place(missed):
        along = (missed[each, t] * ray).sum(-1)
        return dict(place_off=missed.norm(dim=-1).mean(1) / away, place_cm=100 * missed.norm(dim=-1).mean(1), place_along=along.abs() / away, place_aside=(missed[each, t] - along[:, None] * ray).norm(dim=-1) / away, jump_cm=100 * missed.diff(dim=1).norm(dim=-1).mean(1))
    as_true = dict(place=dict(shifts=middle.expand_as(said.shifts)), size=dict(sizes=true.sizes), form=dict(lists=true.lists))
    as_true["place_and_size"] = as_true["place"] | as_true["size"]
    given = {f"overlap_true_{part}": shared_room(replace(said, is_slab=-torch.ones_like(said.is_slab), **own), true) for part, own in as_true.items()}
    off, faced = list_off(said.lists, truth, hit)
    by_side = {f"{side}_side_off": (off * own).sum(-1) / own.sum(-1) for side, own in (("seen", faced), ("unseen", ~faced))}
    rows = dict(overlap=overlap, form_off=off.mean(-1), size_off=(said.sizes / true.sizes).log().abs()) | given | by_side | place(said.shifts - middle) | {f"own_{k}": v for k, v in place(said.votes - middle).items()}
    groups = by_patches_seen("over_half", overlap > OVERLAPS, truth, hit) | by_patches_seen("apd", carried(said, truth, asked), truth, hit)
    for name, one in given.items():
        groups |= by_patches_seen(name.replace("overlap", "over_half"), one > OVERLAPS, truth, hit)
    for name, one in rows.items():
        groups |= by_patches_seen(name, one, truth, hit, torch.nanmedian)
    for name, (low, high) in TURNED.items():
        own = (truth["turned"][t] >= low) & (truth["turned"][t] < high)
        groups |= {f"form_off_turned_{name}": off.mean(-1)[own].mean(), f"over_half_true_place_turned_{name}": (given["overlap_true_place"][own] > OVERLAPS).float().mean()}
    return dict(over_half=(overlap > OVERLAPS).float().mean(), overlap_each=overlap.median(), called_slab=(said.is_slab > 0).float().mean()) | huge | groups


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


# box: The one whose skin is nearest to all the others', at spots around the few surest
def most_agreed(said, members):
    some = members[said.off[members].argsort()[:COMPARED]]
    said, own = said.picked(some), torch.randint(min(len(some), SUREST), (8 * SPOTS,), device="cuda")
    at, apart = said.picked(torch.arange(int(own.amax()) + 1, device="cuda")).spots(len(own))[0][own, torch.arange(len(own), device="cuda")], 0
    for t in JOIN_FRAMES:
        world = torch.einsum("nij,nj->ni", said.turns[own, t], at) + said.shifts[own, t]
        off = said.distance_from(world[None].expand(len(some), -1, 3), t)
        apart = apart + torch.cdist(off, off, p=1).sum(-1)
    return some[apart.argmin()]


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
        held[here] = (said.distance_from(at[here].flatten(0, 1)[None].expand(len(said.off), -1, 3), t) < 0).any(0).view(-1, along)
    return dict(sight_blocked=held.any(-1).float().mean(), air_filled=held.float().mean())


def true_shapes_found(said, truth, count=512):
    whole = (~truth["huge"]).nonzero()[:, 0]
    true = knobs_as_answers(truth, whole, whole[:, None].float())
    at, rooms = zip(*(one.spots(count) for one in (said, true)))
    solid = [one.distance(x) < 0 for x, one in zip(at, (said, true))]
    size = [room * s.float().mean(-1) for room, s in zip(rooms, solid)]
    theirs = [at[1] @ true.turns[:, t].transpose(-1, -2) + true.shifts[:, t, None] for t in JOIN_FRAMES]
    inside = [(said.distance_from(there.flatten(0, 1).expand(len(said.off), -1, 3), t) < 0).view(len(said.off), *solid[1].shape) for t, there in zip(JOIN_FRAMES, theirs)]
    both = torch.stack([(one & solid[1]).float().sum(-1) for one in inside]).mean(0) / solid[1].sum(-1).clamp_min(1) * size[1]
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
    whole = (truth["hit"][asked] >= 0) & ~truth["huge"][truth["hit"][asked]]
    in_world = shared_room(said.picked(whole), true_answers(truth, asked[whole])) > OVERLAPS
    return errors(by_true_camera(said, truth, asked), truth, asked) | dict(over_half_in_world=in_world.float().mean()) | agreement(said, truth, asked)


def keep(out, said, asked):
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(knobs=said.slabs.knobs.detach().cpu(), asked=asked.cpu()) | {f.name: getattr(said, f.name).detach().cpu() for f in fields(said)[1:]}, out)


# box: The grade with no network: free numbers for each patch, half begun at the true ones, to see the most the grade and the join can reach
def free(args):
    truth = to_gpu(Scenes([args.name])[0][2])
    asked = patches_to_ask(truth, args.asked)
    true = true_answers(truth, asked)
    whole = (truth["hit"][asked] >= 0) & ~truth["huge"][truth["hit"][asked]]
    asked, true = asked[whole], true.picked(whole)
    middle, worse = truth["middle"][truth["hit"][asked]][:, None].expand(-1, FRAMES, 3), (torch.arange(len(asked), device="cuda") % 2)[:, None].float()
    lists, sizes, shifts = true.lists * (1 - worse) + worse * true.lists.mean(0), true.sizes.log() + 0.4 * worse[:, 0] * torch.randn(len(asked), device="cuda"), middle + 0.2 * (worse * true.sizes[:, None])[..., None] * torch.randn_like(middle[:, :1])
    free = [x.clone().requires_grad_() for x in (lists, sizes, shifts)]
    optimizer, started = torch.optim.Adam(free, args.rate), time.time()
    for step in range(args.steps + 1):
        lists, sizes, shifts = free
        said = replace(true, is_slab=-true.is_slab, lists=lists, sizes=sizes.exp(), shifts=shifts, votes=shifts)
        alone, worth, seen = pulls(said, [truth], [asked])
        if step % args.every == 0:
            said.off = worth
            print(f"step {step} {time.time() - started:.0f}s {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB true start {alone[worse[:, 0] == 0].mean():.3f} worse start {alone[worse[:, 0] > 0].mean():.3f} | " + printed(seen | errors(said, truth, asked) | agreement(said, truth, asked) | scene_score(said, truth, asked)), flush=True)
        optimizer.zero_grad()
        alone.sum().backward()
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
    rows, some = [], any_patches(ASKED_SCORED // 2, 0)
    for i, (notes, camera, truth) in enumerate(DataLoader(Scenes(names), batch_size=None, num_workers=min(4, len(names)))):
        truth, every = to_gpu(truth), i < joins
        asked = torch.arange(FRAMES * PATCHES ** 2, device="cuda")
        said = answers_of(model, notes, camera, asked)
        if i < kept:
            keep(out / names[i] / f"answers{step}.pt", said, asked)
        rows.append(patch_score(said.picked(some), truth, some) | (scene_score(said, truth, asked) if every else {}))
    return {k: torch.stack([r[k].float().cpu() for r in rows if k in r]).nanmean() for k in rows[0]}


def train(args):
    print(vars(args) | {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, tuple, dict))}, flush=True)
    names = [args.name] if args.name else [f"b{i:06d}" for i in range(args.blocks)]
    held_out = [f"b{args.held_from + i:06d}" for i in range(args.held_out)]
    started, first = time.time(), 0
    with ThreadPoolExecutor(args.workers) as pool:
        notes, cameras, truths = zip(*pool.map(Scenes(names).__getitem__, range(len(names))))
    notes, cameras, truths = [note.cuda() if len(names) <= NOTES_ON_CARD else note.pin_memory() for note in notes], torch.stack(cameras).cuda(), [to_gpu(truth) for truth in truths]
    lists = torch.cat([truth["lists"][truth["listed"]] for truth in truths])
    model = PatchShapes(lists.shape[1], args.rounds).cuda()
    model.list_middle.copy_(lists.mean(0)), model.list_spread.copy_(lists.std(0))
    optimizer, averaged = torch.optim.AdamW(model.parameters(), args.rate, weight_decay=0), AveragedModel(model, multi_avg_fn=average_in)
    if args.resume:
        kept = torch.load(args.out / "step.pt")
        model.load_state_dict(kept["model"]), averaged.load_state_dict(kept["averaged"]), optimizer.load_state_dict(kept["optimizer"])
        assert kept["steps"] == args.steps
        first = kept["step"]
    order = shuffled_forever(len(names))
    print(f"{len(names)} scenes in memory {time.time() - started:.0f}s", flush=True)
    for step in itertools.count(first):
        if step > first and (step % args.every == 0 or step == args.also) or step == args.steps:
            found = scores(averaged, names[:args.scored], args.out, step, joins=args.scored if step == args.steps else 5)
            print(f"step {step} trained on " + printed(found) + f" {time.time() - started:.0f}s", flush=True)
            if held_out:
                found = scores(averaged, held_out, args.out, step, args.held_out if step == args.steps else 1)
                print(f"step {step} held out " + printed(found) + f" {time.time() - started:.0f}s", flush=True)
            torch.save(dict(averaged=averaged.state_dict()), args.out / f"weights{step}.pt")
            torch.save(dict(step=step, steps=args.steps, model=model.state_dict(), averaged=averaged.state_dict(), optimizer=optimizer.state_dict()), args.out / "saving.pt")
            (args.out / "saving.pt").replace(args.out / "step.pt")
        if step == args.steps:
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
            seen = pulls(placed, shown, asked)[2] | dict(same=torch.stack([same_loss(*one) for one in zip(answers, codes, shown, asked, heard)]).mean())
            ((seen["alone"] + seen["votes"] + seen["sure"] + seen["same"] + seen["slab"] + max(KEPT_PULL, 1 - step / (STARTER * args.steps)) * seen["listed"]) / args.parts).backward()
            made.append({k: v.detach() for k, v in seen.items()})
        size = nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = args.rate * min(1, (step + 1) / args.warm) * rate_share(step, args.steps)
        optimizer.step()
        averaged.update_parameters(model)
        if step % 50 == 0 or step - first in (10, 20):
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
    p.add_argument("--warm", type=int, default=1)
    p.add_argument("--rounds", type=int, default=BLOCKS)
    p.add_argument("--asked", type=int, default=ASKED)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--every", type=int, default=250)
    p.add_argument("--also", type=int)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--rate", type=float, default=RATE)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.manual_seed(0)
    dict(free=free, spread=spread, train=train)[args.does](args)


if __name__ == "__main__":
    main()
