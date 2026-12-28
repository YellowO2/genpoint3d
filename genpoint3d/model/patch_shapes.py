import argparse
import itertools
import math
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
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
ASKED, ASKED_SCORED = 512, 1024
ON_BODIES, ON_FLOOR = 0.75, 0.15
SKY = 6.0
SUREST_WORST, JOIN_FRAMES = 1.0, (0, 8, 16, 23)
SEEN_BY = dict(well=(12, math.inf), small=(0, 12), middle=(12, 101), big=(101, math.inf))
HEARD, MATES, BESIDE, REACH, HEARD_SCORED = 256, 192, 64, 2, 1024
POOLS, CODE, SAME, FEWEST_SAY, MOST_SAID, COMPARED, SUREST = 2, 16, 8.0, 2, 512, 32, 8
PULL_PLACE, PULL_ASIDE, PULL_CHANGE, PULL_SIZE, PULL_FORM, SURE_FORM, PULL_LIST, SEEN_POINTS, SPOTS, OUT, UNDER = 5.0, 3.0, 5.0, 1.0, 100.0, 5.0, 1.0, 32, 128, 0.2, 0.02
LINES = 16
PULL_LINES, LINE_EDGE = 1.3, 100
WRITTEN, STILL, TOUCH = 0.9, 0.01, 0.002
USUAL_HALF, THINNEST = 0.2, 0.05
NEAR_SKIN, SEEN_THROUGH, UNSEEN, FARTHEST = 0.02, 0.95, 0.25, 300.0
MADE_UP, CLEARLY_SEEN, OVERLAPS = [MOVI.parent / "blocks384"], 60, 0.5
FROZEN = MOVI.parent / "blocks384_frozen"
NOTES, NOTES_SPREAD = ("pi4motion384.npy", "pi4point384.npy"), Path(__file__).with_name("pi4_notes.npz")
RATE, FIRST_DISTANCE, FIRST_SIZE = 1e-3, 8.0, 0.15
STARTER, KEPT_PULL = 1 / 3, 0.1
SIZE_RANGE, START_KNOBS, START_TURN = 8.0, (0, 0, -2, 0, -0.95, 0, 0, -0.89), (1, 0, 0, 0, 1, 0)
FORM, TURN, LEAST = 11, 6, 0.002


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


# box: What each asked patch says: the list, size, place and turn of its shape, or a slab for the floor and the huge walls, and how sure it is
@dataclass
class Answers:
    slabs: Shapes
    slab_turns: torch.Tensor
    is_slab: torch.Tensor
    lists: torch.Tensor
    sizes: torch.Tensor
    shifts: torch.Tensor
    list_turns: torch.Tensor
    votes: torch.Tensor
    vote_turns: torch.Tensor
    off: torch.Tensor
    code: torch.Tensor

    @classmethod
    def together(cls, parts):
        knobs = torch.cat([one.slabs.knobs for one in parts])
        return cls(still_shapes(knobs), *(torch.cat([getattr(one, f.name) for one in parts]) for f in fields(cls)[1:]))

    def picked(self, some):
        return Answers(self.slabs.picked(some), *(getattr(self, f.name)[some] for f in fields(self)[1:]))

    # box: A shape's turn is from the frame its list is written in, a slab's is its own
    @property
    def turns(self):
        return torch.where(self.is_slab[:, None, None, None] > 0, self.slab_turns, self.list_turns)

    def distance(self, at):
        flat, out = self.is_slab > 0, at.new_empty(at.shape[:2])
        out[flat] = superfrustum(at[flat], self.slabs.knobs[flat])
        out[~flat] = list_reader.distance(self.lists[~flat], at[~flat] / self.sizes[~flat, None, None]) * self.sizes[~flat, None]
        return out

    def distance_from(self, world, t):
        return self.distance((world - self.shifts[:, t, None]) @ self.turns[:, t])

    def half_box(self):
        wide, deep, high, _, dilate, taper, bend, _ = self.slabs.knobs[:, 0].unbind(-1)
        across = wide * taper.clamp_min(1) / 2
        lifted = across * (bend.abs() * torch.pi / 2).sin()
        return torch.stack([across + bend.abs() * high / 2, deep * taper.clamp_min(1) / 2, high / 2 + lifted], -1) + dilate[:, None]

    # box: Spots spread evenly over a little room that holds the whole shape, and how big that room is
    def spots(self, count):
        flat, half = self.is_slab > 0, self.half_box()
        at, room = (torch.rand(len(flat), count, 3, device=flat.device) * 2 - 1) * half[:, None], 8 * half.prod(-1)
        held, share = list_reader.spots_in(self.lists[~flat], count)
        at[~flat], room[~flat] = held * self.sizes[~flat, None, None], share * self.sizes[~flat] ** 3
        return at, room

    def split(self, count):
        return [self.picked(some) for some in torch.arange(len(self.sizes), device=self.sizes.device).split(count)]


# box: Said by all a shape's patches together: the mean of what each says, weighed by the chance it is the same shape times a learned trust
def gathered(codes, others, trust, told):
    told, shared = (trust[..., None] * told).flatten(1), []
    for some in codes.split(ASKED_SCORED):
        mates = same_shape(some, others).sigmoid()
        shared.append((mates @ told).unflatten(1, (trust.shape[1], -1)) / (mates @ trust)[..., None])
    return torch.cat(shared)


# box: Said once for the whole video: every copy of every patch of the shape, weighed by the trust summed over the frames
def own_over_video(trust, told):
    return (trust[..., None] * told).sum(1, keepdim=True) / trust.sum(1, keepdim=True)[..., None]


def gathered_over_video(codes, others, trust, told):
    return gathered(codes, others, trust.sum(1, keepdim=True), own_over_video(trust, told))


def changes(moves):
    return moves - moves.mean(1, keepdim=True)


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


# box: Looks at Pi4's motion notes and its point head's notes, side by side, from the asked patch, through the whole video; every patch hears the same few hundred others, first all of them, then those that see the same shape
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
        self.form, self.each_frame = (nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, out)) for out in (FORM, TURN + 6))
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
        note = gathered_over_video(code[:count], code, trust, torch.cat([x, far], -1))[:, 0]
        said = self.list(note[:, :-1])
        return self.list_middle + self.list_spread * said[:, :-1], FIRST_SIZE * FIRST_DISTANCE * (note[:, -1] + said[:, -1]).exp()

    # box: The patches of one shape say where it is, each from its own camera: one place for the whole video and how it changes from frame to frame
    def places_said(self, count, code, trust, start, moves):
        moves, places = moves.split(3, -1)
        places = start + places
        return gathered_over_video(code[:count], code, trust, places) + changes(gathered(code[:count], code, trust, moves)), own_over_video(trust, places) + changes(moves)

    # box: One clip's patches say their shapes together
    def said(self, count, form, each_frame, copies, trust, eyes, rays, looks, code):
        distance, looks = FIRST_DISTANCE * form[:, 8].exp(), looks[:, None]
        slabs = still_shapes(knobs_from(form[:, None, :8] + form.new_tensor(START_KNOBS))).scaled((distance / METRES)[:, None, None])
        turn, moves = turn_from_6d(each_frame[..., :TURN] + form.new_tensor(START_TURN)), each_frame[..., TURN:].unflatten(-1, (-1, 3))
        moves = (moves @ looks.transpose(-1, -2) * distance[:, None, None, None]).flatten(-2)
        vote_turns = looks @ turn @ looks.transpose(-1, -2)
        list_turns = turn_from_6d(gathered(code[:count], code, trust, vote_turns[..., :2].transpose(-1, -2).flatten(-2)))
        shifts, votes = self.places_said(count, code, trust, (eyes + rays * distance[:, None])[:, None], moves)
        lists, sizes = self.lists_said(count, code, trust, copies, form[:, 8])
        some = slice(count)
        return Answers(slabs.picked(some), (looks @ turn)[some], form[some, 10], lists, sizes, shifts, list_turns, votes[some], vote_turns[some], form[some, 9], code[some])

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
        return [self.said(asked.shape[1], *one) for one in zip(self.form(trusted(self.trust_form, x)), self.each_frame(x).transpose(1, 2), x.transpose(1, 2), trust, *lines_said, code)], own[1]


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
        name = self.names[i]
        return notes_of(file_of(name, "scene.npz").parent, name), made_up_camera(name), made_up(name)


def notes_of(folder, name):
    return torch.cat([torch.from_numpy(np.load(folder / f"{name}.{kind}")).flatten(0, -2) for kind in NOTES], -1)


def file_of(name, kind):
    return next(folder / f"{name}.{kind}" for folder in MADE_UP if (folder / f"{name}.scene.npz").exists())


def every_scene(*starts):
    ready = [{f.name.split(".")[0] for folder in MADE_UP for f in folder.glob(f"*.{kind}")} for kind in ("lists.npz", "scene.npz", "pi4camera384.npy", *NOTES)]
    whole = {name for name in set.intersection(*ready[:3]) if name.startswith(starts)}
    lacking = sorted(whole - set.intersection(*ready[3:]))
    assert not lacking, f"{len(lacking)} scenes lack Pi4's motion or point notes, made by genpoint3d.inputs.blocks --only notes: {lacking[:5]}"
    kinds = [sorted(name for name in whole if name.startswith(start)) for start in starts]
    return [name for some in itertools.zip_longest(*kinds) for name in some if name]


def of_each_kind(names):
    return {start: sum(name.startswith(start) for name in names) for start in ("b0", "b1", "b90", "b95")}


def one_scene(name):
    notes, camera, truth = Scenes([name])[0]
    assert notes.shape == (FRAMES * PATCHES ** 2, NOTE)
    return camera.cuda(), truth


def one_scene_or_none(name):
    try:
        return one_scene(name)
    except Exception:
        print(f"BAD SCENE {name}, left out of this training:\n{traceback.format_exc()}", flush=True)


def weight_of(faced):
    return torch.where(faced, 1.0, UNSEEN)


def made_up_camera(name, frozen=False):
    poses = torch.from_numpy(np.load(FROZEN / f"{name}.pi4camera384.npy" if frozen else file_of(name, "pi4camera384.npy")))
    poses = torch.linalg.inv(poses[0]) @ poses
    return torch.cat([poses[:, :3, 0], poses[:, :3, 1], poses[:, :3, 3], torch.full((FRAMES, 1), float(np.load(file_of(name, "scene.npz"))["intrinsics"][0, 0, 0] / 384))], -1)


# box: The whole true scene moved once, as one, to where Pi4's own cameras best lie on the true ones, so every patch and every frame has the one same target
def into_pi4s_world(truth, to_world, own_eyes, own_looks, pieces):
    left, _, right = torch.linalg.svd((own_looks @ to_world[:, :3, :3].transpose(-1, -2)).mean(0))
    turn = left @ right
    move = (own_eyes - truth["eyes"] @ turn.T).mean(0)
    turns = turn @ truth["turns"]
    turns[:pieces] = turns[:pieces] @ turn.T
    return truth | dict(turns=turns, shifts=truth["shifts"] @ turn.T + move, places=truth["places"] @ turn.T + move, eyes=own_eyes)


# box: A made-up scene of basic shapes, each a shape of its own, the huge walls and the ground slabs of their own, the ground last, at the size and in the world Pi4 sees it; each shape has its true list, its size, its place and turn in every frame from the first frame it is seen in, where its list is written, and spots around it with how far its skin truly is, for the loss only
def made_up(name):
    kept, listed, (own_eyes, own_rays, own_looks) = np.load(file_of(name, "scene.npz")), np.load(file_of(name, "lists.npz")), rays_of(made_up_camera(name).double())
    assert np.allclose(kept["extrinsics"][0], np.eye(4)[:len(kept["extrinsics"][0])], atol=1e-4)
    order, to_world, of = np.r_[1:len(kept["knobs"]), 0], torch.from_numpy(np.linalg.inv(kept["extrinsics"])).double(), torch.from_numpy(np.roll(listed["of"], -1)).long()
    scale = (own_eyes * to_world[:, :3, 3]).sum() / to_world[:, :3, 3].square().sum()
    knobs, turns, shifts, seen = (torch.from_numpy(x) for x in (kept["knobs"][order].astype(float), kept["turns"][order].astype(float), kept["shifts"][order].astype(float), kept["seen"][:, order]))
    knobs[:, [0, 1, 2, 4]] *= scale
    moves = turns.dim() == 4
    if not moves:
        turns, shifts = turns[:, None].expand(-1, FRAMES, 3, 3), shifts[:, None].expand(-1, FRAMES, 3)
    shifts, eyes = shifts * scale, to_world[:, :3, 3] * scale
    huge = of < 0
    labels = torch.from_numpy(kept["labels"]).flatten().long()
    hit = torch.where(labels == 0, -1, (labels - 2) % len(order))
    frames, down, across = np.unravel_index(np.arange(len(hit)), (FRAMES, PATCHES, PATCHES))
    high, wide = kept["hw"] // PATCHES
    pixels = np.stack([across * wide + wide // 2 + 0.5, down * high + high // 2 + 0.5, np.ones(len(hit))], -1)
    rays = torch.from_numpy(np.einsum("nij,nj->ni", np.linalg.inv(kept["intrinsics"])[frames], pixels))
    places = torch.einsum("nij,nj->ni", to_world[frames, :3, :3], rays) * torch.from_numpy(kept["depths"]).flatten()[:, None] * scale + eyes[frames]
    shown = torch.isin(torch.arange(len(order)), hit)
    shown[-1] = True
    pieces, alone = len(listed["size"]), ((of < 0) & shown).nonzero()[:, 0]
    each, first = torch.arange(pieces), torch.stack([(of == k).nonzero()[0, 0] for k in range(pieces)])
    written = torch.from_numpy(listed["frame"]).long() if moves else torch.zeros(pieces, dtype=torch.long)
    of[alone] = pieces + torch.arange(len(alone))
    since = turns[first] @ turns[first, written].transpose(-1, -2)[:, None]
    since_at = torch.einsum("btij,bj->bti", since, torch.from_numpy(listed["middle"]).double() * scale - shifts[first, written]) + shifts[first]
    truth = dict(turns=torch.cat([since, turns[alone], turns[first]]), shifts=torch.cat([since_at, shifts[alone], shifts[first]]), hit=torch.where(hit < 0, -1, of[hit]), seen=seen[:, torch.cat([first, alone])], places=places, eyes=eyes)
    truth = into_pi4s_world(truth, to_world, own_eyes, own_looks, pieces)
    whole = len(first) + len(alone)
    truth |= {f"knob_{k}": torch.cat([truth[k][whole:], truth[k][pieces:whole]]) for k in ("turns", "shifts")} | {k: truth[k][:whole] for k in ("turns", "shifts")}
    hit, frames, rows = truth["hit"], torch.from_numpy(frames), torch.cat([each, torch.zeros_like(alone)])
    lists, sizes, spots, faced, overlap = (torch.from_numpy(listed[k])[rows] for k in ("lists", "size", "spots", "faced", "overlap"))
    huge, sizes, turns, shifts = torch.arange(len(rows)) >= pieces, sizes.double() * scale, truth["turns"], truth["shifts"]
    travel = (shifts - shifts[:, :1]).norm(dim=-1).amax(1) + sizes * (turns - turns[:, :1]).norm(dim=-2).amax((1, 2))
    rays, seen_to = own_rays.flatten(0, 1), (truth["places"] - own_eyes[frames]).norm(dim=-1)
    truth |= dict(rays=rays, seen_to=torch.where(hit < 0, torch.inf, seen_to / rays.norm(dim=-1)))
    hit_at = torch.einsum("nji,nj->ni", turns[hit, frames], truth.pop("places") - shifts[hit, frames])
    truth |= dict(knobs=knobs[torch.cat([first, alone])], hit_at=hit_at, sizes=sizes)
    return {k: v.float() if v.is_floating_point() else v for k, v in truth.items()} | dict(focal=torch.tensor(float(kept["intrinsics"][0, 0, 0] / min(kept["hw"]) * SHORT_SIDE)), lists=lists, spots=spots, faced=faced, huge=huge, written=~huge & (overlap >= WRITTEN), moving=~huge & (travel > STILL))


def in_time(truth, body, at):
    return torch.einsum("ntij,nj->nti", truth["turns"][body], at) + truth["shifts"][body]


# box: While learning, a shape seen by more patches is asked more often, by the root of their number, or every shape but the floor and the huge walls as often
def patches_to_ask(truth, count, equal):
    hit, bodies = truth["hit"], len(truth["turns"]) - 1
    seen = torch.bincount(hit + 1, minlength=bodies + 2)
    evenly = seen.float().clamp_min(1).pow(-0.5)[hit + 1] * ((hit >= 0) & (hit < bodies))
    if equal:
        listed = (hit >= 0) & ~truth["huge"][hit]
        alike = listed / seen[hit + 1].clamp_min(1)
        evenly = torch.where(listed, alike * evenly[listed].sum() / alike.sum(), evenly)
    on_bodies, on_floor = round(ON_BODIES * count), round(ON_FLOOR * count)
    on_sky = count - on_bodies - on_floor if (hit < 0).any() else 0
    asked = [(evenly, on_bodies), ((hit == bodies).float(), count - on_bodies - on_sky), ((hit < 0).float(), on_sky)]
    return torch.cat([torch.multinomial(weight, n, replacement=True) for weight, n in asked if n])


# box: On several cards, each with its own scenes, every count is added over the cards before dividing by it, so the pulls of all cards add up to what one card holding all the scenes would say
def over_cards(total):
    if dist.is_initialized():
        dist.all_reduce(total)
    return total


def middle_and_spread(each):
    each = each.double()
    count, total, squares = (over_cards(x) for x in (each.new_tensor(len(each)), each.sum(0), each.square().sum(0)))
    return (total / count).float(), ((squares - total ** 2 / count) / (count - 1)).sqrt().float()


def mean_of(each, among):
    return each[among].sum() / over_cards(among.sum()).clamp_min(1)


# box: Averaged over a shape's patches first, then over the shapes, so each shape has one say however often it is asked
def one_say_each(each, who):
    _, of, asks = who.unique(return_inverse=True, return_counts=True)
    return (each / asks[of]).sum() / over_cards(torch.tensor(len(asks), device="cuda")).clamp_min(1)


# box: While learning, a patch hears random others, some that see the same shape in other frames, every shape as often, and some just beside it in the picture; true shapes only choose who is heard
def patches_to_hear(truth, asked, seed, count):
    hit, on_shape = truth["hit"], asked[truth["hit"][asked] >= 0]
    seen = torch.bincount(hit[on_shape], minlength=len(truth["turns"]))[hit[on_shape]]
    some, frames = on_shape[torch.multinomial(1 / seen, MATES, replacement=True)], torch.arange(len(hit), device="cuda") // PATCHES ** 2
    mates = torch.multinomial((hit == hit[some, None]) * torch.where(frames == frames[some, None], 1e-6, 1.0), 1)[:, 0]
    some = on_shape[torch.randint(len(on_shape), (BESIDE,), device="cuda")]
    down, across = (some % PATCHES ** 2 // PATCHES, some % PATCHES)
    down, across = ((x + torch.randint(-REACH, REACH + 1, (BESIDE,), device="cuda")).clamp(0, PATCHES - 1) for x in (down, across))
    return torch.cat([any_patches(count, seed), mates, frames[some] * PATCHES ** 2 + down * PATCHES + across])


def asked_places(truth, asked):
    each, frames = torch.arange(len(asked), device="cuda"), asked // PATCHES ** 2
    places = in_time(truth, truth["hit"][asked], truth["hit_at"][asked])
    return places, places[each, frames] - truth["eyes"][frames]


def true_shapes(truth, some, code):
    return Answers(still_shapes(truth["knobs"][some][:, None]), truth["turns"][some], truth["huge"][some] * 2.0 - 1, truth["lists"][some], truth["sizes"][some], truth["shifts"][some], truth["turns"][some], truth["shifts"][some], truth["turns"][some], torch.zeros(len(some), device="cuda"), code)


# box: The true shapes as they were built, from their own numbers and not their lists, for reading only
def built_shapes(truth, some):
    return replace(true_shapes(truth, some, some[:, None].float()), slab_turns=truth["knob_turns"][some], shifts=truth["knob_shifts"][some], is_slab=torch.ones(len(some), device="cuda"))


def true_answers(truth, asked):
    hit = truth["hit"][asked]
    return true_shapes(truth, hit, hit[:, None].float() * SAME)


def sees_huge(truth, asked):
    hit = truth["hit"][asked]
    return (hit >= 0) & truth["huge"][hit]


def looked_at(truth, asked):
    hit, huge = truth["hit"][asked], sees_huge(truth, asked)
    anywhere = torch.multinomial((truth["hit"] == hit[:, None]).float(), SEEN_POINTS, replacement=True)
    at = torch.where(huge[:, None, None], truth["hit_at"][anywhere], truth["hit_at"][asked][:, None])
    return hit >= 0, huge, asked_places(truth, asked)[1], at, truth["eyes"][None].expand(len(asked), -1, -1)


def true_paths(shifts, turns, at):
    return torch.einsum("qtij,qnj->qtni", turns, at) + shifts[:, :, None]


# box: Where spots of the world go when they ride the said shape, each from a frame of its own
def ridden(shifts, turns, paths, since):
    each, spot = torch.arange(len(paths), device="cuda")[:, None], torch.arange(paths.shape[2], device="cuda")
    return true_paths(shifts, turns, torch.einsum("qnji,qnj->qni", turns[each, since], paths[each, since, spot] - shifts[each, since]))


def length(x):
    return (x.square().sum(-1) + 1e-12).sqrt()


# box: How far the said list is from the true distances at spots around the true shape, those by a side the video never sees counting a quarter
def list_off(lists, truth, body):
    some = torch.randint(truth["spots"].shape[1], (len(body), SPOTS), device="cuda")
    spots, faced = truth["spots"][body[:, None], some].float(), truth["faced"][body[:, None], some]
    with torch.autocast("cuda", torch.bfloat16):
        said = list_reader.frozen()(lists, spots[..., :3])
    return list_reader.off_by(said, spots[..., 3]), faced


# box: Sight lines that go past each floor or wall: they cross its plane before what they see, or see only sky
def passing(truth, bodies):
    frames, sides = torch.arange(len(truth["hit"]), device="cuda") // PATCHES ** 2, built_shapes(truth, bodies).half_box().argmin(-1)
    front = truth["turns"][bodies].gather(-1, sides[:, None, None, None].expand(-1, FRAMES, 3, 1))[..., 0]
    along = ((truth["shifts"][bodies] - truth["eyes"]) * front).sum(-1)[:, frames] / (front[:, frames] * truth["rays"]).sum(-1)
    return along, (truth["hit"] != bodies[:, None]) & (along > 0) & (along < (SEEN_THROUGH * truth["seen_to"]).clamp_max(FARTHEST))


# box: Some of those spots of a wall's plane that the video sees through, each in its own frame
def looked_past(truth, body):
    bodies, of = body.unique(return_inverse=True)
    along, past = passing(truth, bodies)
    some = torch.multinomial(past[of] + 1e-9, SEEN_POINTS, replacement=True)
    frames = some // PATCHES ** 2
    return truth["eyes"][frames] + along.where(past, 1)[of[:, None], some, None] * truth["rays"][some], frames, past.any(-1)[of]


# box: How far the slab said for the floor or a wall is from the true one where the video looks at it, as a share of the distance: on the skin it sees, a random step out of it and a step into it by how far the skin is, and which way it faces there; where it sees past an end of the true one, the said slab's end on that side is to be as far away, graded like a size, since the skin of a thin slab is near everywhere and never tells where it ends
def slabs_off(said, true, at, eyes, past_at, past_frames, passed):
    frames, each, half = torch.randint(FRAMES, at.shape[:2], device="cuda"), torch.arange(len(at), device="cuda")[:, None], true.half_box()
    narrow = half.argmin(-1)
    front = true.slab_turns[each, frames, :, narrow[:, None]] * at[each[:, 0], :, narrow].sign()[..., None]
    world = torch.einsum("qnij,qnj->qni", true.slab_turns[each, frames], at) + true.shifts[each, frames]
    far, past_far = (world - eyes[each, frames]).norm(dim=-1), (past_at - eyes[each, past_frames]).norm(dim=-1)
    steps = torch.zeros_like(far), OUT * far * torch.rand_like(far), -(UNDER * far).minimum(half.amin(-1)[:, None])
    spots, on_skin = [world + step[..., None] * front for step in steps], world.clone().requires_grad_()
    def ridden_by(slab, shifts, at, frames):
        return torch.einsum("qnji,qnj->qni", slab.slab_turns[each, frames], at - shifts[each, frames])
    def skin(slab, shifts, at):
        return superfrustum(ridden_by(slab, shifts, at, frames), slab.slabs.knobs) / far
    def facing(slab, shifts):
        return torch.autograd.grad(skin(slab, shifts, on_skin).sum(), on_skin, create_graph=True)[0]
    past = ridden_by(true, true.shifts, past_at, past_frames)
    end = (past.abs() - half[:, None]).masked_fill(F.one_hot(narrow, 3).bool()[:, None], -torch.inf).argmax(-1, keepdim=True)
    ahead = true.slab_turns[each, past_frames].gather(-1, end[..., None].expand(-1, -1, 3, 1))[..., 0] * past.gather(-1, end).sign()
    def past_end(slab, shifts):
        half, along = slab.half_box(), torch.einsum("qnji,qnj->qni", slab.slab_turns[each, past_frames], ahead)
        side = along.abs().masked_fill(F.one_hot(half.argmin(-1), 3).bool()[:, None], -1).argmax(-1, keepdim=True)
        out = ridden_by(slab, shifts, past_at, past_frames).gather(-1, side) * along.gather(-1, side).sign() - half[each, side[..., 0]][..., None]
        return torch.asinh(out[..., 0] / past_far)
    def off(shifts):
        turned = 1 - F.cosine_similarity(facing(said, shifts), facing(true, true.shifts), dim=-1).abs()
        on = sum((skin(said, shifts, at) - skin(true, true.shifts, at)).abs() for at in spots) + turned
        return PULL_PLACE * on.mean(-1) + PULL_SIZE * (past_end(said, shifts) - past_end(true, true.shifts)).abs().mean(-1) * passed
    return off(said.shifts), off(said.votes)


def least_along(distance, start, ray, near, far, looks):
    with torch.no_grad():
        for count in looks:
            depths = near[..., None] + (far - near)[..., None] * torch.linspace(0, 1, count, device="cuda")
            best = depths.gather(-1, distance((start[..., None, :] + depths[..., None] * ray[..., None, :]).flatten(1, 2)).view(depths.shape).argmin(-1, keepdim=True))[..., 0]
            step = (far - near) / (count - 1)
            near, far = (best - step).clamp_min(0), best + step
    return start + best[..., None] * ray


# box: Lines of sight in a frame that sees the true shape, each through a spot near it: a line that meets the true shape must meet the said one, a line that passes it by must pass the said one by, hidden parts counted as the true shape has them. The said list is read at the true place, turn and size, so it teaches only form; the true shape is put at the said place, turn and size, so it teaches only these. Both in shares of the shape's own size
def outline_off(said, truth, body):
    each = torch.arange(len(body), device="cuda")
    frames = torch.multinomial((truth["seen"][:, body].T > 0).float() + 1e-9, 1)[:, 0]
    through = truth["spots"][body[:, None], torch.randint(truth["spots"].shape[1], (len(body), LINES), device="cuda"), :3].float()
    built, turn, shift, size = built_shapes(truth, body), truth["turns"][body, frames], truth["shifts"][body, frames][:, None], truth["sizes"][body][:, None, None]
    skin = lambda at: superfrustum((at * size @ turn.transpose(-1, -2) + shift - built.shifts[each, frames][:, None]) @ built.slab_turns[each, frames], built.slabs.knobs) / size[..., 0]
    eye = truth["eyes"][frames][:, None]
    start = ((eye - shift) @ turn / size).expand_as(through)
    ray = F.normalize(through - start, dim=-1)
    crossed = torch.stack([(-1 - start) / ray, (1 - start) / ray])
    near, far = crossed.amin(0).amax(-1).clamp_min(0), crossed.amax(0).amin(-1)
    meets = skin(least_along(skin, start, ray, near, far, (16, 16, 16))) < 0
    def heard(at):
        with torch.autocast("cuda", torch.bfloat16):
            return list_reader.frozen()(said.lists, at)
    formed = checkpoint(heard, least_along(heard, start, ray, near, far, (12, 6)), use_reentrant=False)
    said_turn, said_size = said.list_turns[each, frames], said.sizes[:, None, None]
    start, ray = ((eye - said.shifts[each, frames][:, None]) @ said_turn / said_size).expand_as(through), ray @ turn.transpose(-1, -2) @ said_turn
    middle = -(start * ray).sum(-1).detach()
    placed = skin(least_along(skin, start, ray, (middle - 3 ** 0.5).clamp_min(0), (middle + 3 ** 0.5).clamp_min(0), (16, 16, 16)))
    met, crosses = torch.sigmoid(-LINE_EDGE * formed.float()), meets.float()
    return 1 - (met * crosses).sum(-1) / (met + crosses - met * crosses).sum(-1).clamp_min(1e-6), torch.where(meets, placed, -placed).relu().mean(-1), crosses.mean(-1)


# box: Loss in the made-up scenes: each patch's shape is pulled to the true shape it looks at, evenly by its place (along the look by the distance, sideways by its own size, a patch at least), its turn, its size and the distances its list says; the ground and any wall too huge to be seen whole say a slab, graded only where the video looks at it: on the skin it sees and past its ends; what all its patches say together is pulled, and what each says by itself too. The place is graded once for the whole video, and how far the shape's ends travel between every two frames is graded in cm, still and moving shapes averaged apart. The distances the list says are graded against how thick the shape is, not how long. The outline: along random lines of sight in one frame that sees the shape, the share of lines its list crosses alike with the true shape, and how far the said place takes the true shape off them. How the floor's and walls' seen spots travel is graded against a patch's width where they are, averaged a shape
def pulls(said, truths, asked):
    true = Answers.together([true_answers(*one) for one in zip(truths, asked)])
    real, huge, line, at, eyes = (torch.cat(x) for x in zip(*(looked_at(*one) for one in zip(truths, asked))))
    written, moving = (torch.cat([truth[k][truth["hit"][own]] for truth, own in zip(truths, asked)]) for k in ("written", "moving"))
    away, look = line.norm(dim=-1), F.normalize(true.shifts - eyes, dim=-1)
    shape, wide = real & ~huge, (2 * true.sizes).maximum(away / PATCHES)
    def missed(shifts, turns):
        miss, ends = shifts - true.shifts, (true.sizes[:, None, None, None] * (turns - true.list_turns)).transpose(-1, -2)
        steady = miss.mean(1, keepdim=True)
        ahead = (steady * look).sum(-1, keepdim=True) * look
        ends_miss = miss[:, :, None] + torch.cat([ends, -ends], 2)
        moved = length(ends_miss[:, :, None] - ends_miss[:, None]).mean((1, 2, 3))
        return length(ahead).mean(-1) / away.maximum(true.sizes), length(steady - ahead).mean(-1) / wide, length(ends).mean((1, 2)) / wide, moved
    (placed, aside, turned, moved), (voted, voted_aside, voted_turn, voted_moved) = missed(said.shifts, said.list_turns), missed(said.votes, said.vote_turns)
    who, still = torch.cat([4096 * i + truth["hit"][own] for i, (truth, own) in enumerate(zip(truths, asked))]), away.new_zeros(())
    thick = torch.cat([-truth["spots"][..., 3].amin(1).float()[truth["hit"][own]] for truth, own in zip(truths, asked)])
    thinner = USUAL_HALF / thick.clamp_min(THINNEST)
    ways = shape & moving, shape & ~moving
    apart = lambda each: PULL_CHANGE * sum(mean_of(each, own) for own in ways) / over_cards(torch.stack([own.sum() for own in ways])).sign().sum()
    since, paths = torch.randint(FRAMES, at[huge].shape[:2], device="cuda"), true_paths(true.shifts[huge], true.slab_turns[huge], at[huge])
    nearer = USUAL_HALF * PATCHES / length(paths - eyes[huge][:, :, None])
    still = PULL_CHANGE * sum(one_say_each((length(ridden(shifts[huge], said.slab_turns[huge], paths, since) - paths) * nearer).mean((1, 2)), who[huge]) for shifts in (said.shifts, said.votes))
    off, faced = (torch.cat(x) for x in zip(*(list_off(own[listed], truth, truth["hit"][some[listed]]) for own, truth, some, listed in zip(said.lists.split(len(asked[0])), truths, asked, shape.split(len(asked[0]))))))
    formed, sized = torch.zeros_like(away).masked_scatter(shape, (off * weight_of(faced)).sum(-1) / weight_of(faced).sum(-1)) * thinner, (said.sizes / true.sizes).log().abs()
    walls, walls_votes = (torch.zeros_like(away).masked_scatter(huge, off) for off in slabs_off(said.picked(huge), true.picked(huge), at[huge], eyes[huge], *(torch.cat(x) for x in zip(*(looked_past(truth, truth["hit"][own[sees_huge(truth, own)]]) for truth, own in zip(truths, asked))))))
    alone, told = (torch.where(huge, walls, PULL_PLACE * placed + PULL_ASIDE * (aside + turned) + PULL_SIZE * sized + pull * formed) for pull in (PULL_FORM, SURE_FORM))
    votes = torch.where(huge, walls_votes, PULL_PLACE * voted + PULL_ASIDE * (voted_aside + voted_turn))
    listed = PULL_LIST * mean_of((said.lists - true.lists).abs().mean(-1), real & written) / middle_and_spread(true.lists[real & written].flatten())[1]
    sure = mean_of(F.smooth_l1_loss(said.off, torch.where(real, told.detach(), SKY), reduction="none"), torch.ones_like(real))
    slab = mean_of(F.binary_cross_entropy_with_logits(said.is_slab, huge.float(), reduction="none"), real)
    form_missed, place_missed, meets = (torch.cat(x) for x in zip(*(outline_off(own, truth, truth["hit"][some]) for own, truth, some in zip(said.split(len(asked[0])), truths, asked))))
    lines = dict(outline_form=PULL_LINES * mean_of(form_missed, shape), outline_place=PULL_ASIDE * mean_of(place_missed * true.sizes / wide, shape), lines_met=mean_of(meets, shape))
    return lines | dict(alone=mean_of(alone, real), placed=mean_of(placed, shape), aside=mean_of(aside, shape), turned=mean_of(turned, shape), moved=apart(moved), voted_moved=apart(voted_moved), still=still, sized=mean_of(sized, shape), formed=mean_of(formed, shape), listed=listed, huge=mean_of(alone, huge), votes=mean_of(votes, real), sure=sure, slab=slab)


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
    skins = []
    for one in (said, true_answers(truth, asked)):
        with torch.enable_grad():
            spots = ((world - one.shifts[:, t, None]) @ one.turns[:, t]).flatten(1, 2).requires_grad_()
            away = one.distance(spots)
            front, = torch.autograd.grad(away.sum(), spots)
        skins.append((away.detach(), front.unflatten(1, (len(t), -1)) @ one.turns[:, t].transpose(-1, -2)))
    (away, front), (_, theirs) = skins
    off = (away.abs() / (world - truth["eyes"][t][:, None]).norm(dim=-1).flatten(1)).mean(-1)
    facing = torch.rad2deg(F.cosine_similarity(front, theirs, dim=-1).abs().clamp(max=1).acos()).mean((1, 2))
    floor, paths = body == len(truth["turns"]) - 1, true_paths(truth["shifts"][body], truth["turns"][body], at)
    jumps = [ridden(said.shifts[:, k:k + 2], said.turns[:, k:k + 2], paths[:, k:k + 2], torch.zeros(at.shape[:2], dtype=torch.long, device="cuda"))[:, 1] - paths[:, k + 1] for k in range(FRAMES - 1)]
    jump, turned = 100 * torch.stack(jumps).norm(dim=-1).mean((0, 2)), degrees(said.turns @ said.turns[:, :1].transpose(-1, -2)).amax(1)
    return {f"{name}_{k}": v for name, own in (("floor", floor), ("wall", ~floor)) for k, v in (("off", off[own].nanmedian()), ("near", (off[own] < NEAR_SKIN).float().mean()), ("jump_cm", jump[own].nanmedian()), ("turned_deg", turned[own].nanmedian()), ("facing_deg", facing[own].nanmedian()))}


# box: Of the sight lines that go past a true wall's ends, the share the wall said for it stands in the way of, for reading only
def wall_blocks(said, truth, asked, lines=256, looks=8):
    shares = []
    for body in truth["huge"][:-1].nonzero()[:, 0]:
        mine, past = (truth["hit"][asked] == body).nonzero()[:, 0], passing(truth, body[None])[1][0].nonzero()[:, 0]
        if len(mine) and len(past):
            slabs, some = said.picked(mine[torch.randint(len(mine), (looks,), device="cuda")]), past[torch.randint(len(past), (lines,), device="cuda")]
            shares.append(stopped(slabs, truth["eyes"][some // PATCHES ** 2], truth["rays"][some], (SEEN_THROUGH * truth["seen_to"][some]).clamp_max(FARTHEST), some // PATCHES ** 2).float().mean())
    return dict(wall_blocks=torch.stack(shares).mean()) if shares else {}


# box: Does a slab stand in the way of a sight line: walk along it, each time as far as the slab is away
def stopped(slabs, eyes, rays, seen_to, frames, steps=96):
    turns, long = slabs.slab_turns[:, frames], rays.norm(dim=-1)
    start, way = torch.einsum("qnji,qnj->qni", turns, eyes - slabs.shifts[:, frames]), torch.einsum("qnji,nj->qni", turns, rays)
    gone, met = torch.zeros(way.shape[:2], device="cuda"), torch.zeros(way.shape[:2], dtype=torch.bool, device="cuda")
    for _ in range(steps):
        away = superfrustum(start + gone[..., None] * way, slabs.slabs.knobs)
        met |= (away < TOUCH) & (gone < seen_to)
        gone = gone + away.clamp_min(TOUCH) / long
    return met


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


# box: How far the gap between a shape and its nearest neighbour is from the true gap, in every frame
def gap_off(said, true, hit):
    middles = true.shifts.mean(1)
    near = (torch.cdist(middles, middles) - true.sizes - true.sizes[:, None]).masked_fill(hit == hit[:, None], torch.inf).argmin(-1)
    miss = said.shifts - true.shifts
    return (miss - miss[near]).norm(dim=-1).mean(1)


# box: How far off each patch's place, change and turn are, for reading only
def motion_errors(said, true, truth, asked):
    hit, each, t, line = truth["hit"][asked], torch.arange(len(asked), device="cuda"), asked // PATCHES ** 2, asked_places(truth, asked)[1]
    ray, away = F.normalize(line, dim=-1), line.norm(dim=-1)
    def place(miss):
        along = (miss[each, t] * ray).sum(-1)
        return dict(place_off=miss.norm(dim=-1).mean(1) / away, place_cm=100 * miss.norm(dim=-1).mean(1), steady_cm=100 * miss.mean(1).norm(dim=-1), change_cm=100 * changes(miss).norm(dim=-1).mean(1), jump_cm=100 * miss.diff(dim=1).norm(dim=-1).mean(1), along_cm=100 * along.abs(), aside_cm=100 * (miss[each, t] - along[:, None] * ray).norm(dim=-1))
    off_turn = said.list_turns @ true.list_turns.transpose(-1, -2)
    rows = place(said.shifts - true.shifts) | {f"own_{k}": v for k, v in place(said.votes - true.shifts).items()} | dict(turn_deg=degrees(off_turn).mean(1), turn_jump_deg=degrees(off_turn[:, 1:] @ off_turn[:, :-1].transpose(-1, -2)).mean(1), gap_cm=100 * gap_off(said, true, hit), size_off=(said.sizes / true.sizes).log().abs())
    groups = by_patches_seen("apd", carried(said, truth, asked), truth, hit)
    for name, one in rows.items():
        groups |= by_patches_seen(name, one, truth, hit, torch.nanmedian) | {f"{name}_{kind}": one[own].nanmedian() for kind, own in (("still", ~truth["moving"][hit]), ("moving", truth["moving"][hit]))}
    return groups


# box: How far off each patch's form is, and the shape it makes with its place, for reading only
def form_errors(said, true, truth, asked):
    hit, overlap, (off, faced) = truth["hit"][asked], shared_room(said, true), list_off(said.lists, truth, truth["hit"][asked])
    as_true = dict(place=dict(shifts=true.shifts), turn=dict(list_turns=true.list_turns), size=dict(sizes=true.sizes), form=dict(lists=true.lists))
    as_true["place_and_size"] = as_true["place"] | as_true["size"]
    given = {f"overlap_true_{part}": shared_room(replace(said, is_slab=-torch.ones_like(said.is_slab), **own), true) for part, own in as_true.items()}
    by_side = {f"{side}_side_off": (off * own).sum(-1) / own.sum(-1) for side, own in (("seen", faced), ("unseen", ~faced))}
    groups = by_patches_seen("over_half", overlap > OVERLAPS, truth, hit)
    for name, one in given.items():
        groups |= by_patches_seen(name.replace("overlap", "over_half"), one > OVERLAPS, truth, hit)
    for name, one in (dict(overlap=overlap, form_off=off.mean(-1)) | given | by_side).items():
        groups |= by_patches_seen(name, one, truth, hit, torch.nanmedian)
    for kind, own in (("still", ~truth["moving"][hit]), ("moving", truth["moving"][hit])):
        groups[f"over_half_{kind}"] = (overlap[own] > OVERLAPS).float().mean()
    shapes, _, by_shape = by_true_shape(hit)
    groups |= by_patches_seen("overlap_once", by_shape(overlap), truth, shapes, torch.nanmedian)
    return dict(over_half=(overlap > OVERLAPS).float().mean(), overlap_each=overlap.median(), overlap_once=by_shape(overlap).nanmedian()) | groups


# box: How far off each patch's shape is from the true one, for reading only: form only where the true list is well written, since the true shape is read from it
@torch.no_grad()
def errors(said, truth, asked):
    hit, true = truth["hit"][asked], true_answers(truth, asked)
    clear = (hit >= 0) & ~truth["huge"][hit] & (truth["seen"].amax(0)[hit] > CLEARLY_SEEN)
    written = clear & truth["written"][hit]
    return form_errors(said.picked(written), true.picked(written), truth, asked[written]) | motion_errors(said.picked(clear), true.picked(clear), truth, asked[clear]) | huge_off(said, truth, asked) | wall_blocks(said, truth, asked) | dict(called_slab=(said.is_slab[clear] > 0).float().mean())


def by_true_shape(hit):
    shapes, of = hit.unique(return_inverse=True)
    return shapes, of, lambda each: torch.zeros(len(shapes), device="cuda").index_reduce_(0, of, each.float(), "mean", include_self=False)


# box: Still or moving, for reading only, in scenes that hold both: what all of a true shape's patches say on average; how far a still shape jumps, how far off a moving shape's way is as a share of saying it never moved, how often each is taken for the other, and how often a moving one is said to travel further than a still one
@torch.no_grad()
def still_or_moving(said, truth, asked):
    hit = truth["hit"][asked]
    clear = (hit >= 0) & ~truth["huge"][hit] & (truth["seen"].amax(0)[hit] > CLEARLY_SEEN)
    said, (shapes, of, by_shape) = said.picked(clear), by_true_shape(hit[clear])
    shifts, turns, sizes = truth["shifts"][shapes][of], truth["turns"][shapes][of], truth["sizes"][shapes][of]
    ways = lambda shifts, turns: changes(shifts[:, :, None] + sizes[:, None, None, None] * torch.cat([turns, -turns], -1).transpose(-1, -2))
    far = by_shape((said.shifts - said.shifts[:, :1]).norm(dim=-1).amax(1) + sizes * (said.list_turns - said.list_turns[:, :1]).norm(dim=-2).amax((1, 2)))
    place_off, way_off = (by_shape((one - true).norm(dim=-1).flatten(1).mean(1)) / by_shape(true.norm(dim=-1).flatten(1).mean(1)) for one, true in ((changes(said.shifts), changes(shifts)), (ways(said.shifts, said.list_turns), ways(shifts, turns))))
    jump, moving = 100 * by_shape((said.shifts - shifts).diff(dim=1).norm(dim=-1).mean(1)), truth["moving"][shapes]
    both = moving.any() & (~moving).any()
    moving, still = moving & both, ~moving & both
    return dict(both_still_jump_cm=jump[still].nanmedian(), both_moving_jump_cm=jump[moving].nanmedian(), both_moving_place_off=place_off[moving].nanmedian(), both_moving_way_off=way_off[moving].nanmedian(), both_still_said_moving=(far[still] > STILL).float().mean(), both_moving_said_still=(far[moving] <= STILL).float().mean(), both_moving_said_further=(far[moving][:, None] > far[still]).float().mean()) | {f"both_still_said_moving_{cm}cm": (far[still] > cm / 100).float().mean() for cm in (2, 5)}


# box: Loss in the made-up scenes: codes near for patches that see the same true shape, far for all others
def same_loss(said, heard_code, truth, asked, heard):
    same = same_shape(said.code, torch.cat([said.code, heard_code]))
    true = truth["hit"][asked][:, None] == truth["hit"][torch.cat([asked, heard])]
    worst = lambda wrong: F.pad(wrong, (0, 1)).logsumexp(-1).sum() / len(asked)
    return worst(same.masked_fill(true, -torch.inf)) + worst((-same).masked_fill(~true, -torch.inf))


# box: How well patches tell same from other, and how far apart the answers of one true shape's patches are, beside how far they are from it, for reading only
@torch.no_grad()
def agreement(said, truth, asked):
    hit = truth["hit"][asked]
    others = ~torch.eye(len(hit), dtype=torch.bool, device="cuda")
    true, told = (hit[:, None] == hit) & others, (same_shape(said.code, said.code) > 0) & others
    rows = (hit >= 0) & truth["written"][hit] & (truth["seen"].amax(0)[hit] > CLEARLY_SEEN) & true.any(-1)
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
def joined(said, fewest=FEWEST_SAY):
    sure = (said.off < SUREST_WORST).nonzero()[:, 0]
    if not len(sure):
        return said.off.argmin()[None]
    same = torch.cat([same_shape(some, said.code[sure]) > 0 for some in said.code[sure].split(ASKED_SCORED)])
    agree, left, kept = torch.stack([some.sum(0) for some in same.split(ASKED_SCORED)]).sum(0), torch.ones_like(sure, dtype=torch.bool), []
    while len(kept) < MOST_SAID and agree.amax() >= fewest * len(said.off) / (FRAMES * PATCHES ** 2):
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
    true = built_shapes(truth, whole)
    at, rooms = zip(*(one.spots(16 * count) for one in (said, true)))
    solid = [one.distance(x) < 0 for x, one in zip(at, (said, true))]
    size = [room * s.float().mean(-1) for room, s in zip(rooms, solid)]
    held = torch.multinomial(solid[1] + 1e-9, count)
    at, held = at[1].gather(1, held[..., None].expand(-1, -1, 3)), solid[1].gather(1, held)
    theirs = [at @ true.turns[:, t].transpose(-1, -2) + true.shifts[:, t, None] for t in JOIN_FRAMES]
    inside = [(said.distance_from(there.flatten(0, 1).expand(len(said.off), -1, 3), t) < 0).view(len(said.off), *held.shape) for t, there in zip(JOIN_FRAMES, theirs)]
    both = torch.stack([(one & held).float().sum(-1) for one in inside]).mean(0) / held.sum(-1).clamp_min(1) * size[1]
    overlap = both / (size[0][:, None] + size[1] - both).clamp_min(1e-9)
    clear, written, moving = (truth["seen"].amax(0) > CLEARLY_SEEN)[whole], truth["written"][whole], truth["moving"][whole]
    pairs = linear_sum_assignment(-(overlap > OVERLAPS).float().cpu() - 0.01 * overlap.cpu())
    found = torch.zeros(overlap.shape[1], dtype=torch.bool, device="cuda")
    found[pairs[1]] = overlap[pairs] > OVERLAPS
    return dict(shapes=torch.tensor(float(len(overlap))), true_clear=clear.sum().float(), clear_found=found[clear].float().mean(), written_found=found[clear & written].float().mean(), unwritten_found=found[clear & ~written].float().mean(), said_real=found.sum() / max(len(overlap), 1), clear_best_overlap=F.pad(overlap, (0, 0, 0, 1)).amax(0)[clear].mean()) | {k: v for name, own in (("found", clear), ("found_moving", clear & moving), ("found_still", clear & ~moving)) for k, v in by_patches_seen(name, found[own], truth, whole[own]).items()}


@torch.no_grad()
def scene_score(said, truth, asked):
    speak, more = joined(said), joined(said, 1)
    found, found_alone = (true_shapes_found(said.picked(own[~sees_huge(truth, asked[own])]), truth) for own in (speak, more))
    scene = "found_in_moving_scenes" if truth["moving"].any() else "found_in_still_scenes"
    return found | {k.replace("found", scene): found[k] for k in ("found_small", "found_middle", "found_big")} | {k.replace("found", "found_alone"): v for k, v in found_alone.items() if "found" in k} | dict(shapes_alone=found_alone["shapes"], said_real_alone=found_alone["said_real"]) | huge_speakers(truth, asked[speak]) | blocked(said.picked(speak), truth)


def keep(out, said, asked):
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(knobs=said.slabs.knobs.detach().cpu(), asked=asked.cpu()) | {f.name: getattr(said, f.name).detach().cpu() for f in fields(said)[1:]}, out)


# box: The middle and spread of each channel of Pi4's notes, over block scenes and MOVi clips, half each
def spread(args):
    totals = []
    for folder in (MADE_UP[0], MOVI):
        kept = sorted(path.name.split(".")[0] for path in folder.glob(f"*.{NOTES[-1]}"))
        notes = [notes_of(folder, name).unflatten(0, (FRAMES, -1))[::6].flatten(0, 1).float() for name in kept[::max(1, len(kept) // 50)]]
        totals += [torch.stack([torch.stack([n.mean(0), n.square().mean(0)]) for n in notes]).mean(0)]
    middle, square = torch.stack(totals).mean(0)
    np.savez(NOTES_SPREAD, notes_middle=middle, notes_spread=(square - middle ** 2).sqrt())


def any_patches(count, seed):
    return torch.randperm(FRAMES * PATCHES ** 2, generator=torch.Generator().manual_seed(seed))[:count].cuda()


# box: When nothing true is known, every patch first says its shape hearing random others; then it hears some at random again and some spread evenly over the shapes just said
@torch.no_grad()
def answers_of(model, notes, camera, asked):
    say = lambda heard, some: model(notes[None].cuda(), camera[None].cuda(), heard[None], some[None])[0][0]
    first = say(any_patches(HEARD_SCORED, 1), torch.arange(FRAMES * PATCHES ** 2, device="cuda"))
    alike = torch.cat([same_shape(some, first.code).sigmoid().sum(1) for some in first.code.split(ASKED_SCORED)])
    even = torch.multinomial((first.off < SUREST_WORST) / alike + 1e-9, HEARD, generator=torch.Generator("cuda").manual_seed(1))
    return say(torch.cat([any_patches(HEARD, 1), even]), asked)


# box: The first picture shown 24 times, so nothing moves, the camera included: how far the model still says the shapes go, and how much of the way they go in the real video it plays from memory, for reading only
@torch.no_grad()
def frozen_video(model, name, truth):
    notes = notes_of(FROZEN, name)
    said = answers_of(model, notes, made_up_camera(name, True), torch.arange(len(notes), device="cuda"))
    hit = truth["hit"][:PATCHES ** 2].repeat(FRAMES)
    clear = (hit >= 0) & ~truth["huge"][hit] & (truth["seen"][0][hit] > CLEARLY_SEEN)
    shapes, of, by_shape = by_true_shape(hit[clear])
    said, true, moving = changes(said.shifts[clear]), changes(truth["shifts"][shapes])[of], truth["moving"][shapes]
    gone, played = 100 * by_shape(said.norm(dim=-1).mean(1)), by_shape((said * true).sum((1, 2)) / true.square().sum((1, 2)))
    return dict(frozen_still_change_cm=gone[~moving].nanmedian(), frozen_moving_change_cm=gone[moving].nanmedian(), frozen_true_change_cm=100 * by_shape(true.norm(dim=-1).mean(1))[moving].nanmedian(), frozen_played=played[moving].nanmedian())


# box: Every patch of every frame is asked and joined on some scenes; each patch's own errors, on a fixed random share, on all of them
def scores(model, names, out, step, kept=1, joins=5, frozen=False):
    rows, some = [], any_patches(ASKED_SCORED // 2, 0)
    for i, (notes, camera, truth) in enumerate(DataLoader(Scenes(names), batch_size=None, num_workers=min(4, len(names)))):
        truth, every = to_gpu(truth), i < joins
        asked = torch.arange(FRAMES * PATCHES ** 2, device="cuda")
        said = answers_of(model, notes, camera, asked)
        if i < kept:
            keep(out / names[i] / f"answers{step}.pt", said, asked)
        rows.append(errors(said.picked(some), truth, some) | agreement(said.picked(some), truth, some) | still_or_moving(said, truth, asked) | (frozen_video(model, names[i], truth) if frozen else {}) | (scene_score(said, truth, asked) if every else {}))
    return {k: torch.stack([r[k].float().cpu() for r in rows if k in r]).nanmean() for k in dict.fromkeys(itertools.chain(*rows))}


def train(args):
    card, cards = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    own = lambda names: [name for name in names if int(name[1:]) % cards == card]
    print(vars(args) | {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, str, tuple, dict))}, flush=True)
    names = [args.name] if args.name else [f"b{args.first + i:06d}" for i in range(args.blocks)]
    held_out = [f"b{args.held_from + i:06d}" for i in range(args.held_out)]
    if args.every_scene:
        left_out = set((args.out / "left_out.txt").read_text().split()) if args.resume and (args.out / "left_out.txt").exists() else set()
        names, held_out = [name for name in every_scene("b0", "b1") if name not in left_out][:args.blocks or None], every_scene("b90", "b95")
        assert len(names) >= args.fewest
        print(of_each_kind(names + held_out), flush=True)
    scored, names, batch = names[:args.scored], own(names), args.batch // cards
    assert batch * cards == args.batch
    started, first = time.time(), 0
    readers = ThreadPoolExecutor(args.workers)
    cameras, truths = map(list, zip(*readers.map(one_scene, names)))
    lists = torch.cat([truth["lists"][truth["written"]] for truth in truths]).cuda()
    model = PatchShapes(lists.shape[1], args.rounds).cuda()
    for kept, right in zip((model.list_middle, model.list_spread), middle_and_spread(lists)):
        kept.copy_(right)
    if cards > 1:
        for kept in model.state_dict().values():
            dist.broadcast(kept, 0)
    optimizer, averaged = torch.optim.AdamW(model.parameters(), args.rate, weight_decay=args.decay), AveragedModel(model, multi_avg_fn=average_in)
    if args.resume:
        kept = torch.load(args.out / "step.pt", map_location="cuda")
        model.load_state_dict(kept["model"]), averaged.load_state_dict(kept["averaged"]), optimizer.load_state_dict(kept["optimizer"])
        assert kept["steps"] == args.steps
        first = kept["step"]
    order = shuffled_forever(len(names))

    def next_batch():
        some = list(itertools.islice(order, batch))
        return some, [readers.submit(lambda name: notes_of(file_of(name, "scene.npz").parent, name).pin_memory(), names[i]) for i in some]
    coming = next_batch()
    print(f"{len(names)} scenes read {time.time() - started:.0f}s", flush=True)
    for step in itertools.count(first):
        if step > first and (step % args.every == 0 or step == args.also) or step == args.steps:
            if card == 0:
                torch.save(dict(averaged=averaged.state_dict()), args.out / f"weights{step}.pt")
                torch.save(dict(step=step, steps=args.steps, model=model.state_dict(), averaged=averaged.state_dict(), optimizer=optimizer.state_dict()), args.out / "saving.pt")
                (args.out / "saving.pt").replace(args.out / "step.pt")
                found = scores(averaged, scored, args.out, step, 2, joins=args.scored if step == args.steps else 5, frozen=args.frozen)
                print(f"step {step} trained on " + printed(found) + f" {time.time() - started:.0f}s", flush=True)
                if held_out:
                    some = held_out if step == args.steps else held_out[:args.held_out]
                    found = scores(averaged, some, args.out, step, 2, joins=len(some) if step == args.steps else 5, frozen=args.frozen)
                    print(f"step {step} held out " + printed(found) + f" {time.time() - started:.0f}s", flush=True)
            new = [name for name in own(every_scene("b0", "b1")) if name not in names and name not in left_out] if args.every_scene and not args.blocks and step < args.steps else []
            read = dict(zip(new, readers.map(one_scene_or_none, new)))
            good = [name for name in new if read[name]]
            if len(good) < len(new):
                left_out |= set(new) - set(good)
                with (args.out / "left_out.txt").open("a") as f:
                    f.write("".join(f"\n{name}" for name in new if name not in good))
            if good:
                more_cameras, more_truths = map(list, zip(*(read[name] for name in good)))
                names, cameras, truths = names + good, cameras + more_cameras, truths + more_truths
                order = shuffled_forever(len(names))
                coming = next_batch()
                print(f"step {step} now on {len(names)} scenes {of_each_kind(names)} {time.time() - started:.0f}s", flush=True)
        if step == args.steps:
            break
        made = []
        optimizer.zero_grad()
        for part in range(args.parts):
            (some, reading), coming = coming, next_batch()
            shown = [to_gpu(truths[i]) for i in some]
            asked = torch.stack([patches_to_ask(truth, args.asked, args.equal) for truth in shown])
            heard = torch.stack([patches_to_hear(*one, args.batch * (args.parts * step + part) + cards * i + card, args.heard) for i, one in enumerate(zip(shown, asked))])
            answers, codes = model(torch.stack([notes.result().cuda(non_blocking=True) for notes in reading]), torch.stack([cameras[i] for i in some]), heard, asked)
            seen = pulls(Answers.together(answers), shown, asked) | dict(same=torch.stack([same_loss(*one) for one in zip(answers, codes, shown, asked, heard)]).sum() / args.batch)
            ((seen["outline_form"] + seen["outline_place"] + seen["alone"] + seen["votes"] + seen["moved"] + seen["voted_moved"] + seen["still"] + seen["sure"] + seen["same"] + seen["slab"] + max(KEPT_PULL, 1 - step / (STARTER * args.steps)) * seen["listed"]) / args.parts).backward()
            made.append({k: v.detach() for k, v in seen.items()})
        for kept in model.parameters():
            over_cards(kept.grad)
        size = nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = args.rate * min(1, (step + 1) / args.warm) * rate_share(step, args.steps)
        optimizer.step()
        averaged.update_parameters(model)
        if step % 50 == 0 or step - first in (10, 20):
            read = over_cards(torch.stack([torch.stack(list(m.values())) for m in made]).mean(0))
            print(f"step {step} {time.time() - started:.0f}s {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB grad {size:.1f} " + printed(dict(zip(made[0], read))), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("does", choices=("spread", "train"))
    p.add_argument("--name")
    p.add_argument("--folders", nargs="+", default=["blocks384"])
    p.add_argument("--blocks", type=int, default=0)
    p.add_argument("--decay", type=float, default=0.05)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--held-out", type=int, default=0)
    p.add_argument("--held-from", type=int, default=900_000)
    p.add_argument("--scored", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--every-scene", action="store_true")
    p.add_argument("--fewest", type=int, default=300)
    p.add_argument("--heard", type=int, default=HEARD)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--frozen", action="store_true")
    p.add_argument("--equal", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warm", type=int, default=500)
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
    MADE_UP[:] = [MOVI.parent / folder for folder in args.folders]
    if "LOCAL_RANK" in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[int(os.environ["LOCAL_RANK"])]
        dist.init_process_group(os.environ.get("BETWEEN_CARDS", "nccl"), timeout=timedelta(hours=1))
    torch.manual_seed(args.seed + int(os.environ.get("RANK", 0)))
    dict(spread=spread, train=train)[args.does](args)


if __name__ == "__main__":
    main()
