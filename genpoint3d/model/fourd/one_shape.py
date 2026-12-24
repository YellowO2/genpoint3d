# box: one brain, and every object made once, on the pixels of the frame where it looks biggest (kept_once.py), drawn from there into every frame
import argparse
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from genpoint3d.model.fourd.data import MOVI, STREET
from genpoint3d.model.fourd.kept_once import CRUMB, NEAR, biggest, drawn, lens, pieces, points_in_world, sheets, thickness, unmissed
from genpoint3d.model.fourd.one_brain import MOVI_FRAMES, PATCH, STREET_FRAMES, STREETS_UNSEEN, VAL, OneBrain, borders, centred, gathered, gathered_notes, movi_clip, on_gpu, street_clip, true_rays, unpainted

POLE, SKY, BUILDING, CAR = 38, 29, 3, 5
COULD_MOVE = (1, 2, 4, 5, 6, 7, 13, 14, 22, 35, 36, 47, 104)
TILE = 8
WIDER = 0.5
SHARPER = 2
FINE = SHARPER * PATCH
WIDTH = 256
HEADS = 8
ROUNDS = 3
WAVES = 6
FARTHEST = 60
LEAST, TALL = 40, 40
MELTED = 0.5
WARMUP = 5
MOVED = 0.2
CHECKED = 100000
COUNTS = 800
GENTLY = 0.1
FARTHEST_OFF, PIXEL_COUNTS = 10, 0.05
POINTS = 32
AT_ONCE = 4096
AHEAD = 3
TERMS = ("stickers", "their unseen parts", "there or not", "in every frame", "moves", "moves or not")


def waves(x):
    turns = x[..., None] * torch.pi * 2.0 ** torch.arange(-2, WAVES - 2, device=x.device)
    return torch.cat([turns.sin(), turns.cos()], -1).flatten(-2)


# box: a sticker's tokens talk to each other, then read the sticker's own notes from every frame
class Look(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.TransformerDecoderLayer(WIDTH, HEADS, 4 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)

    def forward(self, tokens, memory, not_mine, not_my_notes):
        with torch.autocast("cuda", torch.bfloat16):
            return self.layer(tokens[None], memory[None], tgt_mask=not_mine, memory_mask=not_my_notes)[0]


# nothing looks outside its own sticker or object, so they are done a few at a time; tokens come sorted by whose they are
def looked(look, tokens, memory, mine, theirs):
    part = mine.unique_consecutive(return_inverse=True, return_counts=True)
    chunk = ((part[2].cumsum(0) - part[2]) // AT_ONCE)[part[1]]
    made = []
    for one in chunk.unique_consecutive():
        some = chunk == one
        noted = (theirs >= mine[some][0]) & (theirs <= mine[some][-1])
        made.append(checkpoint(look, tokens[some], memory[noted], mine[some][:, None] != mine[some], mine[some][:, None] != theirs[noted], use_reentrant=False))
    return torch.cat(made)


class OneShape(nn.Module):
    def __init__(self):
        super().__init__()
        self.read, self.where = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, WIDTH)), nn.Linear(10 * 2 * WAVES, WIDTH)
        self.looks = nn.ModuleList(Look() for _ in range(ROUNDS))
        self.far = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))
        self.there = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, FINE ** 2))
        self.when, self.seen_at, self.follows, self.gone = nn.Embedding(24, WIDTH), nn.Linear(6 * 2 * WAVES, WIDTH), nn.ModuleList(Look() for _ in range(2)), nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 7))
        for last in (self.far[-1], self.gone[-1], self.there[-1]):
            nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        nn.init.ones_(self.there[-1].bias)
        nn.init.ones_(self.gone[-1].bias[6:])

    # box: each sticker starts as what the depth reader said there, on its own pixels or from the frame that saw it; its own tokens move each patch of it nearer or farther
    def forward(self, b):
        s = b["sheet"]
        own = self.read(b["notes"].flatten(0, 1).float())
        memory = own[s["note"]] + self.where(waves(s["note_at"]))
        tokens = torch.where(s["at_home"][:, None], own[s["home_note"]], 0) + self.where(waves(s["token_at"]))
        for look in self.looks:
            tokens = looked(look, tokens, memory, s["token_piece"], s["note_piece"])
        tokens = tokens.float()
        far = s["start"] - GENTLY * self.far(tokens)[s["token"], 0]
        return far, self.followed(tokens, memory, s, b) | dict(there=torch.where(s["first"], torch.inf, self.there(tokens)[s["token"], s["place"][2] % FINE * FINE + s["place"][3] % FINE]))

    # box: where each object is in every frame: it starts from the middle of its own pixels there, and its own notes, each with its place in the world, correct that; a still one says it has not moved
    def followed(self, tokens, memory, s, b):
        T, bodies = len(b["world_to_camera"]), b["bodies"]
        whose, noted = [torch.searchsorted(bodies, b["whose"][s[kind]]) for kind in ("token_piece", "note_piece")]
        self_of = summed(tokens, whose, len(bodies)) / torch.bincount(whose, minlength=len(bodies))[:, None]
        asked = (self_of[:, None] + self.when.weight[:T] + self.seen_at(waves(F.pad(b["followed"], (0, 3))))).flatten(0, 1)
        body = torch.arange(len(bodies), device=asked.device).repeat_interleave(T)
        memory = memory + self.when(s["note"] // s["patches"]) + self.seen_at(waves(s["note_place"]))
        for look in self.follows:
            asked = looked(look, asked, memory, body, noted)
        said = self.gone(asked.float()).reshape(len(bodies), T, 7)
        return dict(shift=b["followed"] + GENTLY * said[..., :3], turn=GENTLY * said[..., 3:6], moving=said[..., 6].mean(1))


def turned(v):
    zero = torch.zeros_like(v[..., 0])
    return torch.matrix_exp(torch.stack([zero, -v[..., 2], v[..., 1], v[..., 2], zero, -v[..., 0], -v[..., 1], v[..., 0], zero], -1).reshape(*v.shape[:-1], 3, 3))


# a move turns a thing around its own middle and shifts it, in units of its distance
def moved(said, middle, distance):
    turn = turned(said["turn"])
    made = torch.eye(4, device=middle.device).expand(*turn.shape[:2], 4, 4).clone()
    made[..., :3, :3] = turn
    made[..., :3, 3] = middle[:, None] + said["shift"] * distance[:, None, None] - torch.einsum("otij,oj->oti", turn, middle)
    return made


def summed(values, names, count):
    return torch.zeros(count, *values.shape[1:], device=values.device).index_add(0, names, values)


# every place on every sticker: which piece, which token, where on it, and its true depth; what is laid out where comes from the model's own depth and kinds, the truth is only what to learn
def laid_out(b):
    depth, rays, cameras = b["sharp_depth"], b["sharp_rays"], b["world_to_camera"]
    guess = b["rest"].exp().repeat_interleave(SHARPER, 1).repeat_interleave(SHARPER, 2)
    T, height, width = depth.shape
    grid = (height // FINE, width // FINE)
    b["moves"], b["moves_known"], b["moving"] = moves(b)
    back = torch.linalg.inv(b["moves"])[b["sharp_labels"], torch.arange(T, device=depth.device)[:, None, None]]
    true_world = torch.einsum("thwij,thwj->thwi", back[..., :3, :3], points_in_world(depth, rays, cameras)) + back[..., :3, 3]
    world, whole = points_in_world(guess, rays, cameras), torch.isin(b["kinds"], torch.tensor(COULD_MOVE, device=depth.device))[b["sharp_labels"]]
    piece = pieces(b["sharp_labels"], world, b["kinds"][b["sharp_labels"]] != SKY, TILE, whole, torch.linalg.inv(cameras)[:, :3, 3])
    owner = biggest(piece)
    b["whose"] = torch.zeros(len(owner), dtype=torch.long, device=depth.device).scatter_(0, piece[piece >= 0], b["sharp_labels"][piece >= 0])
    layers, focal, middle = sheets(guess, world, piece, owner, rays, cameras[owner], WIDER, whole)
    near, kept = [torch.stack(one) for one in zip(*layers)]
    true_near, true_kept = [torch.stack(one) for one in zip(*sheets(depth, true_world, torch.where(depth > 0, piece, -1), owner, rays, cameras[owner] @ b["moves"][b["whose"], owner], WIDER, whole)[0])]
    layer, home, row, column = (kept >= 0).nonzero(as_tuple=True)
    name = kept[layer, home, row, column]
    across = kept.shape[3] // FINE
    cell = ((layer * T + home) * (kept.shape[2] // FINE) + row // FINE) * across + column // FINE
    pairs, token = (name * (cell.max() + 1) + cell).unique(return_inverse=True)
    count = len(owner)
    in_layer = layer == 0
    place = torch.stack([column, row], 1).float()
    centre = summed(place[in_layer], name[in_layer], count) / summed(torch.ones_like(place[in_layer]), name[in_layer], count).clamp_min(1)
    apart = place - centre[name]
    size = torch.zeros(count, device=place.device).scatter_reduce(0, name[in_layer], apart[in_layer].abs().amax(1), "amax").clamp_min(1)
    uv = apart / size[name, None]
    pad = (int(WIDER * height), int(WIDER * width))
    in_row, in_column = row - pad[0], column - pad[1]
    inside = (in_row >= 0) & (in_row < height) & (in_column >= 0) & (in_column < width)
    note = (home * grid[0] + in_row.clamp(0, height - 1) // FINE) * grid[1] + in_column.clamp(0, width - 1) // FINE
    each = summed(torch.ones_like(size[name]), token, len(pairs))[:, None]
    average = lambda values: summed(values, token, len(pairs)) / each
    eye = -torch.einsum("tji,tj->ti", cameras[:, :3, :3], cameras[:, :3, 3])
    eye = (eye - eye[0]) / 10
    looking = lambda frame, spot: torch.einsum("nji,nj->ni", cameras[frame, :3, :3], F.pad(spot, (0, 1), value=1.0))
    first = torch.zeros(len(pairs), dtype=torch.long, device=token.device).scatter_(0, token, torch.arange(len(token), device=token.device))
    kind = torch.stack([layer.float(), (size[name] / SHARPER).log() / 5], 1)
    token_at = torch.cat([looking(home[first], average((place - middle[home]) / focal[home])), eye[home[first]], average(uv).clamp(-3, 3), kind[first]], 1)
    t, r, c = (piece >= 0).nonzero(as_tuple=True)
    whose = piece[t, r, c]
    spot = (t * grid[0] + r // FINE) * grid[1] + c // FINE
    seen_pairs, which, many = (whose * (spot.max() + 1) + spot).unique(return_inverse=True, return_counts=True)
    note_piece, note_spot = seen_pairs // (spot.max() + 1), seen_pairs % (spot.max() + 1)
    ray = summed(rays[t, :, r, c], which, len(seen_pairs)) / many[:, None]
    frame = note_spot // (grid[0] * grid[1])
    note_at = torch.cat([looking(frame, ray), eye[frame], torch.zeros_like(ray), torch.full_like(ray[:, :1], 2), (many / FINE ** 2)[:, None].float()], 1)
    b["pieces"], b["owner"] = piece, owner
    b["sheet"] = dict(count=count, piece=name, token=token, start=-near[layer, home, row, column].log(), true=-torch.where(true_kept == kept, true_near, near)[layer, home, row, column].log(), known=(true_kept == kept)[layer, home, row, column], place=(layer, home, row, column), shape=near.shape, focal=focal, middle=middle,
                      token_piece=name[first], token_at=token_at, home_note=note[first], at_home=inside[first], note=note_spot, note_piece=note_piece, note_at=note_at,
                      first=layer == 0, patches=grid[0] * grid[1],
                      back=torch.linalg.inv(cameras[owner]))
    b["sheet"]["sure"] = (in_layer & b["sheet"]["known"]).nonzero()[:, 0]
    b["sheet"]["chance"] = 1 / torch.bincount(name[b["sheet"]["sure"]], minlength=count)[name[b["sheet"]["sure"]]]
    b["bodies"] = b["whose"][b["sheet"]["token_piece"]].unique()
    centre, distance = middles_of_things(world, b["sharp_labels"], piece >= 0, (guess * (piece >= 0)), torch.isin(b["kinds"], torch.tensor(COULD_MOVE, device=depth.device)))
    b["followed"] = ((centre - centre[:, :1]) / distance[:, None, None])[b["bodies"]]
    owned = b["whose"][note_piece]
    place = summed(world[t, r, c], which, len(seen_pairs)) / many[:, None]
    b["sheet"]["note_place"] = torch.cat([(place - centre[owned, 0]) / distance[owned, None], (place - centre[owned, frame]) / distance[owned, None]], 1).clamp(-3, 3)
    return b


# the middle of what the model sees of each thing in every frame, the nearest seen frame's where it is hidden, counted from the first; what cannot move stays at one middle
def middles_of_things(world, labels, seen, away, could):
    T, count = len(world), len(could)
    names = (labels * T + torch.arange(T, device=labels.device)[:, None, None])[seen]
    points, many = world[seen], torch.bincount(names, minlength=count * T)
    begins, found = many.cumsum(0) - many, torch.zeros(count * T, 3, device=world.device)
    for axis in range(3):
        order = points[:, axis].argsort()
        order = order[names[order].argsort(stable=True)]
        found[:, axis] = points[order, axis][(begins + many // 2).clamp_max(len(order) - 1)]
    found, enough = found.reshape(count, T, 3), many.reshape(count, T) >= CRUMB
    enough = torch.where(enough.any(1, keepdim=True), enough, many.reshape(count, T) == many.reshape(count, T).amax(1, keepdim=True))
    moment = torch.arange(T, device=world.device)
    nearest = ((moment[:, None] - moment).abs() + 1000 * ~enough[:, None]).argmin(2)
    found = found.gather(1, nearest[..., None].expand(-1, -1, 3))
    distance = summed(away[seen], labels[seen], count) / many.reshape(count, T).sum(1).clamp_min(1)
    return torch.where(could[:, None, None], found, found[:, :1]), distance.clamp_min(0.1)


# where each thing has gone since the first frame it is seen, from its true box; still things have not moved; where a thing that could move and has no box went is not known
def moves(b):
    T, inverse = len(b["world_to_camera"]), torch.linalg.inv
    placed = inverse(b["world_to_camera"])[None] @ b["boxes"]
    seen = torch.stack([torch.bincount(one[z > 0], minlength=len(placed)) for one, z in zip(b["sharp_labels"], b["sharp_depth"])])
    first = placed[torch.arange(len(placed), device=placed.device), ((seen.T > 0) & placed.isfinite().flatten(2).all(-1)).int().argmax(1)]
    missing, still = first.isnan().flatten(1).any(1), torch.eye(4, device=placed.device)
    gone = placed @ inverse(torch.where(missing[:, None, None], still, first))[:, None]
    path = placed[..., :3, 3]
    moved = ~missing & ((path.nan_to_num(-torch.inf).amax(1) - path.nan_to_num(torch.inf).amin(1)).norm(dim=-1) > MOVED)
    known = moved[:, None] & gone.isfinite().flatten(2).all(-1)
    lost = missing & torch.isin(b["true_kinds"], torch.tensor(COULD_MOVE, device=placed.device))
    return torch.where(known[..., None, None], gone, still), known | ~(moved | lost)[:, None], moved


def poles_of(b):
    found = []
    for body in b["labels"].unique():
        if b["kinds"][body] == POLE:
            mine = (b["labels"] == body) & (b["depth"] > 0)
            if any(m.sum() >= LEAST and m.any(1).sum() >= TALL and z[m].max() <= FARTHEST for m, z in zip(mine, b["depth"])):
                found.append(body)
    return torch.tensor(found, dtype=torch.long)


def moments(name, given):
    return np.linspace(0, (MOVI_FRAMES if name.startswith("f") else STREET_FRAMES) - 1, given).round().astype(int)


# box: the notes, depth and scale of Pi4 as published, whose depth our map training made worse on new streets, and the map and kinds of our brain, saved once a clip
@torch.no_grad()
def seen_by_brains(pi4, brain, meanings, name, given):
    ts = moments(name, given)
    b = on_gpu((movi_clip if name.startswith("f") else street_clip)(name, ts, ts))
    _, log_depth, plain, _, _, scale = pi4(b["start"].float(), np.arange(given), b["picture"], keep=True)
    _, _, notes, tags, _, _ = brain(b["start"].float(), np.arange(given), b["picture"], keep=True)
    names = gathered(tags).unique(return_inverse=True)[1]
    return dict(notes=plain.half().cpu(), rest=(log_depth + scale.log()).cpu(), names=names.short().cpu(), kinds=None if name.startswith("f") else named(brain, meanings, notes, names).cpu())


# what the brains said, laid out as stickers, with the truth to learn and to score; one scale for the whole clip comes from the truth, as in the test, so that the depth and the given camera agree
@torch.no_grad()
def prepared(folder, name, given):
    said = put_on(torch.load(folder / f"{name}.pt"), "cuda")
    b = (movi if name.startswith("f") else street)(name, moments(name, given))
    b["true_labels"], b["true_kinds"] = b["labels"], b["kinds"]
    b["on_mover"], b["poles"] = moves(b)[2][b["labels"]] & (b["depth"] > 0), poles_of(b)
    b["notes"], b["rest"] = said["notes"], said["rest"] - shift_to_metres(said["rest"], b)
    grouped(b, said["names"].long(), said["kinds"])
    laid_out(b)
    return b


# a MOVi clip has no sharper truth than its pixels; its background stands still and every toy could move
def movi(name, given):
    b = on_gpu(movi_clip(name, given, given))
    finer = lambda one: one.repeat_interleave(SHARPER, 1).repeat_interleave(SHARPER, 2)
    b["sharp_depth"], b["sharp_labels"] = finer(b["depth"]), finer(b["labels"])
    first, height, width = b["rays"][:, :, :1, :1], *b["depth"].shape[1:]
    step = (b["rays"][:, :, -1:, -1:] - first) / (width - 1)
    row, column = torch.meshgrid(*[(torch.arange(SHARPER * n, device="cuda") - SHARPER // 2) / SHARPER for n in (height, width)], indexing="ij")
    b["sharp_rays"] = first + step * torch.stack([column, row])
    poses = torch.from_numpy(np.load(MOVI / f"{name}.poses.npy")[:, given]).float().cuda()
    b["boxes"] = F.pad(b["world_to_camera"] @ poses, (0, 0, 0, 0, 0, 0, 1, 0), value=torch.nan)
    b["kinds"] = torch.tensor([BUILDING] + len(poses) * [CAR], device="cuda")
    return b


def street(name, given):
    b = on_gpu(street_clip(name, given, given))
    sharp, saved = np.load(STREET / f"{name}.sharp.npz"), np.load(STREET / f"{name}.clip.npz")
    b["sharp_depth"] = torch.from_numpy(sharp["depth"][given]).cuda()
    b["sharp_labels"] = torch.from_numpy(unpainted(sharp["labels"][given].astype(np.int64) + 1, np.r_[0, saved["kinds"]])).cuda()
    b["sharp_rays"] = torch.from_numpy(true_rays(np.repeat(saved["K"][None], len(given), 0), saved["hw"], b["sharp_depth"].shape[1:])).cuda()
    same = b["sharp_rays"][:, :, SHARPER // 2::SHARPER, SHARPER // 2::SHARPER]
    assert (same - b["rays"]).abs().max() < 1e-5, "the sharp pixels and the pixels do not point the same way"
    boxes = STREET / f"{name}.boxes.npz"
    poses = np.load(boxes)["poses"][:, given] if boxes.exists() else np.full((len(saved["kinds"]), len(given), 4, 4), np.nan)
    b["boxes"] = F.pad(torch.from_numpy(poses).float().cuda(), (0, 0, 0, 0, 0, 0, 1, 0), value=torch.nan)
    return b


def put_on(b, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}


# what every kind of thing looks like to the kind reader, over all the streets
def kinds_of_streets(names):
    clips = [np.load(STREET / f"{name}.clip.npz") for name in names]
    kinds, meanings = np.concatenate([c["kinds"] for c in clips]), np.concatenate([centred(c["meanings"])[1:] for c in clips])
    return np.unique(kinds), F.normalize(torch.from_numpy(np.stack([meanings[kinds == k].mean(0) for k in np.unique(kinds)])).float(), dim=1).cuda()


def named(brain, meanings, notes, names):
    bodies, own = gathered_notes(notes, names)
    kinds = torch.zeros(int(names.max()) + 1, dtype=torch.long, device=names.device)
    kinds[bodies] = torch.from_numpy(meanings[0]).cuda().long()[(F.normalize(brain.kind(own), dim=1) @ meanings[1].T).argmax(1)]
    return kinds


# the model's own map: a group learns to move like the object most of its pixels are on
def grouped(b, names, kinds):
    count = int(b["true_labels"].max()) + 1
    whose = torch.bincount((names * count + b["true_labels"]).flatten(), minlength=(int(names.max()) + 1) * count).reshape(-1, count).argmax(1)
    b["labels"], b["sharp_labels"] = names, names.repeat_interleave(SHARPER, 1).repeat_interleave(SHARPER, 2)
    b["boxes"], b["true_kinds_of_map"], b["kinds"] = b["boxes"][whose], b["true_kinds"], b["true_kinds"][whose] if kinds is None else kinds
    b["true_kinds"] = b["true_kinds"][whose]


def shift_to_metres(rest, b):
    valid = b["depth"] > 0
    return (rest[valid] - b["depth"][valid].log()).median()


def each_object(off, labels, valid):
    frames = torch.arange(len(labels), device=labels.device)[:, None, None] * (labels.max() + 1)
    return each_piece(off[valid].abs(), (labels + frames)[valid].unique(return_inverse=True)[1])


def each_piece(off, names, least=20):
    counts = torch.bincount(names).float()
    return (summed(off, names, len(counts)) / counts.clamp_min(1))[counts >= least].mean()


# where a sticker's places are at the moment of its own frame
def in_the_world(far, some, s):
    _, home, row, column = [one[some] for one in s["place"]]
    ahead = F.pad((torch.stack([column, row], 1) - s["middle"][home]) / s["focal"][home], (0, 1), value=1.0)
    return torch.einsum("nij,nj->ni", s["back"][s["piece"][some], :3, :3], ahead * far[some].exp()[:, None]) + s["back"][s["piece"][some], :3, 3]


# from its own frame, back to where the object was first seen, and on to every frame
def onward(moves, b):
    home = moves[b["whose"], b["owner"]]
    return moves[b["whose"]] @ torch.linalg.inv(home)[:, None]


# box: every object put into every frame: how many pixels is it from where it truly is?
def off_in_every_frame(far, moves, b):
    s, picture = b["sheet"], b["depth"].shape[1:]
    n = len(s["sure"])
    some = s["sure"][torch.cat([torch.randint(n, (CHECKED // 2,), device=far.device), torch.searchsorted(s["chance"].cumsum(0), torch.rand(CHECKED // 2, device=far.device) * s["chance"].sum()).clamp_max(n - 1)])]
    piece, (focal, middle) = s["piece"][some], lens(b["rays"])
    whose = b["whose"][piece]
    said, true = [torch.einsum("ntij,nj->nti", into[..., :3, :3], in_the_world(one, some, s)) + into[..., :3, 3]
                  for one, into in ((far, (b["world_to_camera"] @ onward(moves, b))[piece]), (s["true"], (b["world_to_camera"] @ onward(b["moves"], b))[piece]))]
    spot = lambda one: one[..., :2] / one[..., 2:].clamp_min(0.5) * focal + middle
    seen = b["moves_known"][whose] & (true[..., 2] > 1) & (spot(true) >= 0).all(-1) & (spot(true) < torch.tensor([picture[1], picture[0]], device=far.device)).all(-1)
    return (spot(said) - spot(true)).norm(dim=-1).clamp_max(FARTHEST_OFF)[seen].mean()


def move_errors(said, b):
    s, bodies = b["sheet"], b["bodies"]
    whose = torch.searchsorted(bodies, b["whose"][s["piece"]])
    order = s["sure"][(whose[s["sure"]] + torch.rand(len(s["sure"]), device=whose.device)).argsort()]
    counts = torch.bincount(whose[s["sure"]], minlength=len(bodies))
    some = order[(counts.cumsum(0) - counts)[:, None] + (torch.rand(len(bodies), POINTS, device=whose.device) * counts[:, None]).long().clamp_max(len(order) - 1)]
    pieces_of, points = s["piece"][some.flatten()], in_the_world(s["true"], some.flatten(), s)
    start = torch.linalg.inv(b["moves"][b["whose"], b["owner"]])[pieces_of]
    points = (torch.einsum("nij,nj->ni", start[:, :3, :3], points) + start[:, :3, 3]).reshape(len(bodies), POINTS, 3)
    middle, distance = points.mean(1), s["true"][some].exp().mean(1)
    put = lambda moves: torch.einsum("otij,onj->otni", moves[..., :3, :3], points) + moves[..., None, :3, 3]
    return (put(moved(said, middle, distance)) - put(b["moves"][bodies])).norm(dim=-1).mean(-1), distance, b["moves_known"][bodies] & (counts > 0)[:, None]


# box: compared with the truth, every reasonably big object the same: the stickers themselves, in every frame, and the moves
def losses(stickers, said, b):
    s = b["sheet"]
    far = stickers - own_scale(stickers, s)
    apart, first, unseen = (far - s["true"]).abs(), s["sure"], ~s["first"] & s["known"]
    of = b["whose"][s["piece"]]
    gone, distance, known = move_errors(said, b)
    gone, moving, sure = gone / distance[:, None], b["moving"][b["bodies"]], known.any(1)
    return torch.stack([apart[first].mean() + each_piece(apart[first], of[first], COUNTS), 0.5 * (apart[unseen].mean() + each_piece(apart[unseen], of[unseen], 20)), 0.1 * F.binary_cross_entropy_with_logits(said["there"][~s["first"]], s["known"][~s["first"]].float()),
                        PIXEL_COUNTS * off_in_every_frame(far, said_moves(far, said, moving, b), b), sum(gone[some].sum() / some.sum().clamp_min(1) for some in (known & moving[:, None], known & ~moving[:, None])), 0.1 * F.binary_cross_entropy_with_logits(said["moving"][sure], moving[sure].float())])


def own_scale(stickers, s):
    return (stickers - s["true"])[s["sure"]].median()


# where the model says each object is in every frame, one that does not move left where it is
def said_moves(far, said, moving, b):
    s, bodies = b["sheet"], b["bodies"]
    whose = torch.searchsorted(bodies, b["whose"][s["piece"]])
    n = torch.bincount(whose, minlength=len(bodies))
    distance = summed(far.exp(), whose, len(bodies)) / n
    points = in_the_world(far, torch.arange(len(whose), device=whose.device), s) - (said["shift"] * distance[:, None, None])[whose, b["owner"][s["piece"]]]
    made = moved(said, summed(points, whose, len(bodies)) / n[:, None], distance)
    moves = torch.eye(4, device=far.device).expand_as(b["moves"]).clone()
    moves[bodies] = torch.where(moving[:, None, None, None], made, moves[bodies])
    return moves


# box: draw the stickers into a frame: every pixel shows the object the map says is there
@torch.no_grad()
def composed(log_depth, there, moves, b, frames):
    s, (height, width) = b["sheet"], b["depth"].shape[1:]
    near, kept = torch.zeros(s["shape"], device=log_depth.device), torch.full(s["shape"], -1, device=log_depth.device)
    near[s["place"]], kept[s["place"]] = (-log_depth).exp(), torch.where(there, s["piece"], -1)
    home = (1 / near[0].clamp_min(1e-6))[:, int(WIDER * SHARPER * height):, int(WIDER * SHARPER * width):][:, :SHARPER * height, :SHARPER * width]
    front = drawn(list(zip(near, kept)), thickness(home, b["pieces"], b["owner"], s["focal"]), s["focal"], s["middle"], b["rays"], b["world_to_camera"], b["whose"], moves, b["labels"], frames, SHARPER)
    missed = ~front.isfinite() & (b["depth"][frames] > 0)
    front = unmissed(front, b["labels"][frames], missed)
    return front.clamp(1e-3, 1e4).log(), missed, missed & ~front.isfinite()


def scores(log_depth, b, poles):
    valid, true = b["depth"] > 0, torch.where(b["depth"] > 0, b["depth"], 1).log()
    off = torch.where(valid, log_depth - true, 0)
    bends, kept, placed, behind = [], [], [], []
    for t in range(len(off)):
        for p in poles:
            mine = (b["labels"][t] == p) & valid[t]
            if mine.sum() < LEAST or mine.any(1).sum() < TALL or b["depth"][t][mine].max() > FARTHEST:
                continue
            here = true[t][mine].median()
            bends.append((off[t][mine].std() * here.exp()).item()); placed.append(off[t][mine].median().abs().item())
            ring = (F.max_pool2d(mine[None].float(), 11, 1, 5)[0] > 0) & ~mine & valid[t] & (true[t] > here + 0.1)
            if ring.sum() >= 20:
                kept.append(((log_depth[t][ring].median() - log_depth[t][mine].median()) / (true[t][ring].median() - here)).item())
                behind.append(off[t][ring].median().item())
    window = lambda x: F.unfold(x[:, None].float(), 5, padding=2).reshape(len(x), 25, *x.shape[1:])
    air = torch.where(window(valid) > 0, (log_depth[:, None] - window(true)).abs(), 9).amin(1) > 0.05
    return {"bend m": np.median(bends), "worst tenth m": np.percentile(bends or [np.nan], 90), "place off %": 100 * np.median(placed), "step kept": np.median(kept), "melted %": 100 * np.mean(np.array(kept) < MELTED), "behind off %": 100 * np.median(behind),
            "in the air %": 100 * air[borders(b["depth"]) & valid].float().mean().item(), "all pixels %": 100 * off[valid].abs().mean().item(), "each object %": 100 * each_object(off, b["labels"], valid).item()}


def right(log_depth, b, poles):
    valid = b["depth"] > 0
    true = torch.where(b["depth"] > 0, b["depth"], 1).log()
    around = F.unfold(torch.where(b["depth"] > 0, b["depth"], 1e9)[:, None].log(), 3, padding=1).reshape(len(true), 9, *true.shape[1:])
    good = lambda off, where=valid: 100 * (off[where] < 0.05).float().mean().item()
    return {"within 5% %": good((log_depth - true).abs()), "on moving things %": good((log_depth - true).abs(), b["on_mover"]), "on what could move %": good((log_depth - true).abs(), b["could_move"]), "within 20 m %": good((log_depth - true).abs(), valid & (b["depth"] < NEAR)), "one pixel off allowed %": good((log_depth[:, None] - around).abs().amin(1))} | scores(log_depth, b, poles)


@torch.no_grad()
def look(model, folder, names, given, frames, path, true=False):
    rows, saved = {"stickers": [], "pixel by pixel": []}, {}
    for i, name in enumerate(names):
        b = prepared(folder, name, given)
        s, (stickers, said) = b["sheet"], model(b)
        rest = b["rest"] - shift_to_metres(b["rest"], b)
        stickers = s["true"] if true else stickers - own_scale(stickers, s)
        moves = b["moves"] if true else said_moves(stickers, said, said["moving"] > 0, b)
        log_depth, missed, nothing = composed(stickers, s["known"] if true else said["there"] > 0, moves, b, frames)
        some = {"depth": b["depth"][frames], "labels": b["true_labels"][frames], "on_mover": b["on_mover"][frames]}
        some["could_move"] = torch.isin(b["true_kinds_of_map"], torch.tensor(COULD_MOVE, device="cuda"))[some["labels"]] & (some["depth"] > 0)
        gone, _, known = move_errors(said, b)
        moving = b["moving"][b["bodies"]]
        rows["stickers"].append(right(log_depth, some, b["poles"]) | {"missed first %": 100 * missed.float().mean().item(), "nothing drawn %": 100 * nothing.float().mean().item(), "there or not right %": 100 * ((said["there"] > 0) == s["known"])[~s["first"]].float().mean().item(), "off in every frame px": off_in_every_frame(stickers, moves, b).item(),
                                                                       "moves off m": gone[moving[:, None] & known].median().item(), "moves or not right %": 100 * ((said["moving"] > 0) == moving)[known.any(1)].float().mean().item()})
        rows["pixel by pixel"].append(right(rest[frames], some, b["poles"]))
        saved |= {f"{k}{i}": v.cpu().numpy() for k, v in (("stickers", log_depth), ("rest", rest[frames]), ("true", some["depth"]), ("labels", some["labels"]), ("rays", b["rays"][frames]))}
    np.savez(path, **saved)
    return "".join(f"\n  {how}: " + ", ".join(f"{k} {np.nanmean([r[k] for r in each]):.2f}" for k in each[0]) for how, each in rows.items())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", help="learn only these, scored on them too"); p.add_argument("--brain", type=Path, required=True); p.add_argument("--init", type=Path); p.add_argument("--movi", type=int, default=0, help="learn from this many MOVi clips in place of the streets, scored on 10 more"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000); p.add_argument("--every", type=int, default=250); p.add_argument("--given", type=int, default=6); p.add_argument("--scored", type=int, nargs="+", default=[1, 4]); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); args.out.mkdir(parents=True, exist_ok=True)
    streets = sorted(f.name.split(".")[0] for f in STREET.glob("*.sharp.npz"))
    learned = args.clips or [name for name in streets if name not in STREETS_UNSEEN]
    judged = args.clips or [name for name in streets if name in STREETS_UNSEEN]
    if args.movi:
        learned, judged = [name for name in sorted(f.name.split(".")[0] for f in MOVI.glob("*.pi4enc384.npy")) if name not in VAL and name[0] == "f"][:args.movi], VAL[:10]
    folder = args.out / "clips"; folder.mkdir(exist_ok=True)
    pi4, brain, meanings = OneBrain().cuda().eval(), OneBrain().cuda().eval(), kinds_of_streets([name for name in streets if name not in STREETS_UNSEEN])
    brain.load_state_dict(torch.load(args.brain, map_location="cuda"))
    for name in dict.fromkeys(judged + learned):
        if not (folder / f"{name}.pt").exists():
            torch.save(seen_by_brains(pi4, brain, meanings, name, args.given), folder / f"{name}.pt"); print(name, flush=True)
    del pi4, brain; torch.cuda.empty_cache()
    model = OneShape().cuda()
    if args.init:
        told = model.load_state_dict({k: v for k, v in torch.load(args.init, map_location="cuda").items() if k in model.state_dict()}, strict=False); print("new:", told.missing_keys, flush=True)
    optimiser = torch.optim.AdamW([{"params": [p for p in model.parameters() if (p.ndim > 1) == wide], "weight_decay": 0.05 if wide and not args.clips else 0} for wide in (True, False)], lr=args.lr)
    print("true values in:", look(model, folder, judged, args.given, args.scored, args.out / "true.npz", True), flush=True)
    print("step 0 judged:", look(model, folder, judged, args.given, args.scored, args.out / "step0.npz"), flush=True)
    warming = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda done: min(1, (done + 1) / WARMUP) * (1 if args.clips else 0.5 * (1 + np.cos(np.pi * done / args.steps))))
    began, said, readers = time.time(), [], ThreadPoolExecutor(AHEAD)
    read = lambda: readers.submit(prepared, folder, rng.choice(learned), args.given)
    waiting = deque(read() for _ in range(AHEAD))
    for step in range(1, args.steps + 1):
        b = waiting.popleft().result(); waiting.append(read())
        terms = losses(*model(b), b)
        assert terms.isfinite().all(), dict(zip(TERMS, terms.tolist()))
        terms.sum().backward(); said.append(terms.detach())
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step(); warming.step(); optimiser.zero_grad()
        if step % 50 == 0:
            print(f"step {step}: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(TERMS, torch.stack(said).mean(0).tolist())) + f" ({(time.time() - began) / step:.1f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True); said = []
        if step % args.every == 0:
            print(f"step {step} judged:", look(model, folder, judged, args.given, args.scored, args.out / f"step{step}.npz"), flush=True)
            if not args.clips:
                print(f"step {step} learned:", look(model, folder, learned[:5], args.given, args.scored, args.out / f"learned{step}.npz"), flush=True)
            torch.save(model.state_dict(), args.out / "model.pt")


if __name__ == "__main__":
    main()
