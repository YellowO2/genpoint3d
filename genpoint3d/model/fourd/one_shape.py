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

from genpoint3d.model.fourd.data import MOVI, STREET, STREET_MANY, STREET_SMALL, STREET_TRUTH
from genpoint3d.model.fourd.kept_once import CRUMB, NEAR, biggest, drawn, lens, pieces, points_in_world, sheets, thickness, unmissed
from genpoint3d.model.fourd.matches import EVERY, Matches, fitted_moves
from genpoint3d.model.fourd.one_brain import BLOCKS, MOVI_FRAMES, PATCH, MANY_FRAMES, STREETS_UNSEEN, VAL, OneBrain, borders, centred, gathered, gathered_notes, many_clip, movi_clip, on_gpu, true_rays, unpainted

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
AT_ONCE = 4096
AHEAD = 3
JUDGED = 10
TERMS = ("stickers", "their unseen parts", "there or not", "in every frame")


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
        for last in (self.far[-1], self.there[-1]):
            nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        nn.init.ones_(self.there[-1].bias)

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
        return far, torch.where(s["first"], torch.inf, self.there(tokens)[s["token"], s["place"][2] % FINE * FINE + s["place"][3] % FINE])

def summed(values, names, count):
    return torch.zeros(count, *values.shape[1:], device=values.device).index_add(0, names, values)


# every place on every sticker: which piece, which token, where on it, and its true depth; what is laid out where comes from the model's own depth and kinds, the truth is only what to learn
def laid_out(b):
    depth, rays, cameras, true_cameras = b["sharp_depth"], b["sharp_rays"], b["world_to_camera"], b["true_cameras"]
    guess = b["rest"].exp().repeat_interleave(SHARPER, 1).repeat_interleave(SHARPER, 2)
    T, height, width = depth.shape
    grid = (height // FINE, width // FINE)
    b["moves"], b["moves_known"], b["moving"] = moves(b)
    back = torch.linalg.inv(b["moves"])[b["sharp_labels"], torch.arange(T, device=depth.device)[:, None, None]]
    true_world = torch.einsum("thwij,thwj->thwi", back[..., :3, :3], points_in_world(depth, b["true_sharp_rays"], true_cameras)) + back[..., :3, 3]
    world, whole = points_in_world(guess, rays, cameras), torch.isin(b["kinds"], torch.tensor(COULD_MOVE, device=depth.device))[b["sharp_labels"]]
    piece = pieces(b["sharp_labels"], world, b["kinds"][b["sharp_labels"]] != SKY, TILE, whole, torch.linalg.inv(cameras)[:, :3, 3])
    owner = biggest(piece)
    b["whose"] = torch.zeros(len(owner), dtype=torch.long, device=depth.device).scatter_(0, piece[piece >= 0], b["sharp_labels"][piece >= 0])
    layers, focal, middle = sheets(guess, world, piece, owner, rays, cameras[owner], WIDER, whole)
    near, kept = [torch.stack(one) for one in zip(*layers)]
    true_near, true_kept = [torch.stack(one) for one in zip(*sheets(depth, true_world, torch.where(depth > 0, piece, -1), owner, b["true_sharp_rays"], true_cameras[owner] @ b["moves"][b["whose"], owner], WIDER, whole)[0])]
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
                      first=layer == 0, patches=grid[0] * grid[1])
    b["sheet"]["sure"] = (in_layer & b["sheet"]["known"]).nonzero()[:, 0]
    b["sheet"]["chance"] = 1 / torch.bincount(name[b["sheet"]["sure"]], minlength=count)[name[b["sheet"]["sure"]]]
    b["bodies"] = b["whose"][b["sheet"]["token_piece"]].unique()
    shown = torch.bincount(b["labels"][:, ::EVERY, ::EVERY].flatten(), minlength=len(b["kinds"]))
    could = b["bodies"][torch.isin(b["kinds"][b["bodies"]], torch.tensor(COULD_MOVE, device=depth.device)) & (shown[b["bodies"]] > 0)]
    b["fitted"] = torch.eye(4, device=depth.device).expand_as(b["moves"]).clone()
    if "matched" in b and len(could):
        said, _, gone = fitted_moves(b, b["rest"].exp(), b["labels"], could, torch.arange(T, device=depth.device), b["matched"], b["matched_seen"])
        b["fitted"][could] = torch.where(gone[:, None, None, None], said, b["fitted"][could])
    return b


# where each thing has gone since the first frame it is seen, from its true box; still things have not moved; where a thing that could move and has no box went is not known
def moves(b):
    T, inverse = len(b["true_cameras"]), torch.linalg.inv
    placed = inverse(b["true_cameras"])[None] @ b["boxes"]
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
    return np.linspace(0, (MOVI_FRAMES if name.startswith("f") else MANY_FRAMES) - 1, given).round().astype(int)


# one lens for the whole clip, the straightest through every pixel's ray: how much a pixel turns the ray, and where the first one points
def lens_said(rays):
    ends = []
    for axis, ray in ((2, rays[:, 0]), (1, rays[:, 1])):
        said = ray.mean((0, 3 - axis))
        step = torch.arange(len(said), device=rays.device) - (len(said) - 1) / 2
        slope = (step * said).sum() / (step * step).sum()
        ends.append([said.mean() - slope * (len(said) - 1) / 2, slope])
    return torch.tensor(ends)


def rays_of(lens, size, count, sharper=1):
    (left, across), (top, down) = lens.tolist()
    row, column = torch.meshgrid(*[(torch.arange(sharper * n, device="cuda") - sharper // 2) / sharper for n in size], indexing="ij")
    return torch.stack([left + across * column, top + down * row])[None].expand(count, -1, -1, -1)


def at_scale(poses, scale):
    return torch.cat([torch.cat([poses[:, :3, :3], poses[:, :3, 3:] * scale], 2), poses[:, 3:]], 1)


# box: what the frozen brain says of a clip, saved once: its notes, depth, camera, lens and scale, our map and kinds, and for a clip that is scored, Pi4's own matches between the frames
@torch.no_grad()
def seen_by_brain(brain, matches, meanings, name, given):
    ts = moments(name, given)
    b = on_gpu((movi_clip if name.startswith("f") else many_clip)(name, ts, ts))
    rays, log_depth, notes, tags, poses, scale = brain(b["start"].float(), np.arange(given), b["picture"], keep=True)
    names = gathered(tags).unique(return_inverse=True)[1]
    said = dict(notes=notes.half().cpu(), rest=(log_depth + scale.log()).cpu(), names=names.short().cpu(), lens=lens_said(rays).cpu(), camera=torch.linalg.inv(at_scale(poses, scale)).cpu(), kinds=None if name.startswith("f") else named(brain, meanings, notes, names).cpu())
    if matches:
        whole = brain.geometry(b["start"].float(), BLOCKS.patch_positions(given, *[n // PATCH for n in b["picture"].shape[2:]], "cuda"))
        said["matched"], said["matched_seen"] = [one.half().cpu() for one in matches(b["start"], whole, b["picture"], range(given))]
    return said


# what the brain said, laid out as stickers, with the truth only to learn and to score; one scale for the whole clip comes from the truth, as in the test, on its depth and its camera alike
@torch.no_grad()
def prepared(folder, name, given):
    said = put_on(torch.load(folder / f"{name}.pt"), "cuda")
    b = (movi if name.startswith("f") else street)(name, moments(name, given))
    b["true_labels"], b["true_kinds"] = b["labels"], b["kinds"]
    b["true_cameras"] = b["world_to_camera"]
    b["on_mover"], b["poles"] = moves(b)[2][b["labels"]] & (b["depth"] > 0), poles_of(b)
    shift = shift_to_metres(said["rest"], b)
    b["notes"], b["rest"] = said["notes"], said["rest"] - shift
    b["true_sharp_rays"], size = b["sharp_rays"], b["depth"].shape[1:]
    b["world_to_camera"] = at_scale(said["camera"], (-shift).exp())
    b["rays"], b["sharp_rays"] = [rays_of(said["lens"], size, given, sharper) for sharper in (1, SHARPER)]
    b |= {k: said[k] for k in ("matched", "matched_seen") if k in said}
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


# a street comes in two sizes: its outlines on every second pixel, and with street_fetch's --truth its depth and boxes there
def street(name, given):
    b = on_gpu(many_clip(name, given, given))
    with np.load(STREET_SMALL / f"{name}.npz") as small, np.load(STREET_TRUTH / f"{name}.npz") as truth:
        b["sharp_depth"] = torch.from_numpy(truth["depth"][given]).float().cuda()
        b["sharp_labels"] = torch.from_numpy(unpainted(small["labels"][given].astype(np.int64) + 1, np.r_[0, small["kinds"]])).cuda()
        b["sharp_rays"] = torch.from_numpy(true_rays(np.repeat(small["K"][None], len(given), 0), small["hw"], b["sharp_depth"].shape[1:])).cuda()
        b["boxes"] = F.pad(torch.from_numpy(truth["poses"][:, given]).float().cuda(), (0, 0, 0, 0, 0, 0, 1, 0), value=torch.nan)
    middle = np.s_[:, SHARPER // 2::SHARPER, SHARPER // 2::SHARPER]
    b["depth"] = b["sharp_depth"][middle]
    assert (b["sharp_labels"][middle] == b["labels"]).all() and (b["sharp_rays"][:, :, SHARPER // 2::SHARPER, SHARPER // 2::SHARPER] - b["rays"]).abs().max() < 1e-5, "the sharp pixels and the pixels are not the same places"
    return b


def put_on(b, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}


# what every kind of thing looks like to the kind reader, over all the streets
def kinds_of_streets():
    clips = [np.load(f) for f in sorted(STREET.glob("*.clip.npz")) if f.name.split(".")[0] not in STREETS_UNSEEN]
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


# from its own frame, back to where the object was first seen, and on to every frame
def onward(moves, b):
    home = moves[b["whose"], b["owner"]]
    return moves[b["whose"]] @ torch.linalg.inv(home)[:, None]


# from each sticker's own camera into the camera of every frame
def into_cameras(moves, cameras, b):
    return cameras @ onward(moves, b) @ torch.linalg.inv(cameras[b["owner"]])[:, None]


def before_its_camera(far, some, s):
    _, home, row, column = [one[some] for one in s["place"]]
    return F.pad((torch.stack([column, row], 1) - s["middle"][home]) / s["focal"][home], (0, 1), value=1.0) * far[some].exp()[:, None]


# box: every object put into every frame by its true move: how many pixels is it from where it truly is?
def off_in_every_frame(far, b):
    s, picture = b["sheet"], b["depth"].shape[1:]
    n = len(s["sure"])
    some = s["sure"][torch.cat([torch.randint(n, (CHECKED // 2,), device=far.device), torch.searchsorted(s["chance"].cumsum(0), torch.rand(CHECKED // 2, device=far.device) * s["chance"].sum()).clamp_max(n - 1)])]
    piece, (focal, middle) = s["piece"][some], lens(b["rays"])
    into = into_cameras(b["moves"], b["true_cameras"], b)[piece]
    said, true = [torch.einsum("ntij,nj->nti", into[..., :3, :3], before_its_camera(one, some, s)) + into[..., :3, 3] for one in (far, s["true"])]
    spot = lambda one: one[..., :2] / one[..., 2:].clamp_min(0.5) * focal + middle
    seen = b["moves_known"][b["whose"][piece]] & (true[..., 2] > 1) & (spot(true) >= 0).all(-1) & (spot(true) < torch.tensor([picture[1], picture[0]], device=far.device)).all(-1)
    return (spot(said) - spot(true)).norm(dim=-1).clamp_max(FARTHEST_OFF)[seen].mean()


# box: compared with the truth, every reasonably big object the same: the stickers themselves, and in every frame, carried there by the true moves
def losses(stickers, there, b):
    s = b["sheet"]
    far = stickers - own_scale(stickers, s)
    apart, first, unseen = (far - s["true"]).abs(), s["sure"], ~s["first"] & s["known"]
    of = b["whose"][s["piece"]]
    return torch.stack([apart[first].mean() + each_piece(apart[first], of[first], COUNTS), 0.5 * (apart[unseen].mean() + each_piece(apart[unseen], of[unseen], 20)), 0.1 * F.binary_cross_entropy_with_logits(there[~s["first"]], s["known"][~s["first"]].float()),
                        PIXEL_COUNTS * off_in_every_frame(far, b)])


# how far, on average, the places of each thing's sticker are from where they truly are, carried by its move and the camera's from its own frame into every frame
def moves_off(moves, cameras, b):
    s = b["sheet"]
    piece, places = s["piece"][s["sure"]], F.pad(before_its_camera(s["true"], s["sure"], s), (0, 1), value=1.0)
    apart, whose, count = into_cameras(moves, cameras, b) - into_cameras(b["moves"], b["true_cameras"], b), b["whose"][piece], len(b["moves"])
    off = [summed(torch.einsum("nij,nj->ni", apart[piece, t, :3], places).norm(dim=1), whose, count) / torch.bincount(whose, minlength=count) for t in range(moves.shape[1])]
    return torch.where(b["moves_known"], torch.stack(off, 1), torch.nan)[b["bodies"]]


def own_scale(stickers, s):
    return (stickers - s["true"])[s["sure"]].median()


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
        if true:
            b["world_to_camera"] = b["true_cameras"]
        s, (stickers, there) = b["sheet"], model(b)
        rest = b["rest"] - shift_to_metres(b["rest"], b)
        stickers = s["true"] if true else stickers - own_scale(stickers, s)
        moves = b["moves"] if true else b["fitted"]
        log_depth, missed, nothing = composed(stickers, s["known"] if true else there > 0, moves, b, frames)
        some = {"depth": b["depth"][frames], "labels": b["true_labels"][frames], "on_mover": b["on_mover"][frames]}
        some["could_move"] = torch.isin(b["true_kinds_of_map"], torch.tensor(COULD_MOVE, device="cuda"))[some["labels"]] & (some["depth"] > 0)
        off, moving = moves_off(moves, b["true_cameras"] if true else b["world_to_camera"], b), b["moving"][b["bodies"]]
        said_moving = (moves[b["bodies"]] - torch.eye(4, device="cuda")).abs().flatten(1).amax(1) > 1e-4
        rows["stickers"].append(right(log_depth, some, b["poles"]) | {"missed first %": 100 * missed.float().mean().item(), "nothing drawn %": 100 * nothing.float().mean().item(), "there or not right %": 100 * ((there > 0) == s["known"])[~s["first"]].float().mean().item(), "off in every frame px": off_in_every_frame(stickers, b).item(),
                                                                       "moves off m": off[moving].nanmedian().item(), "moves or not right %": 100 * (said_moving == moving)[off.isfinite().any(1)].float().mean().item()})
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
    streets = sorted(f.stem for f in STREET_TRUTH.glob("scene_*.npz") if (STREET_MANY / f.name).exists() and "making" not in f.name)
    learned = args.clips or [name for name in streets if name not in STREETS_UNSEEN]
    judged = args.clips or [name for name in STREETS_UNSEEN if name in streets][:JUDGED]
    if args.movi:
        learned, judged = [name for name in sorted(f.name.split(".")[0] for f in MOVI.glob("*.pi4enc384.npy")) if name not in VAL and name[0] == "f"][:args.movi], VAL[:JUDGED]
    folder = args.out / "clips"; folder.mkdir(exist_ok=True)
    brain, matches, meanings = OneBrain().cuda().eval(), Matches().cuda().eval(), kinds_of_streets()
    brain.load_state_dict(torch.load(args.brain, map_location="cuda"))
    for name in dict.fromkeys(judged + learned):
        if not (folder / f"{name}.pt").exists():
            torch.save(seen_by_brain(brain, matches if name in judged else None, meanings, name, args.given), folder / f"{name}.pt"); print(name, flush=True)
    del brain, matches; torch.cuda.empty_cache()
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
