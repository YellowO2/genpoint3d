# box: the merged model's first version: the frozen brain, Find's map, the object reader and its two heads (object_reader.py); every object is made once, on the pixels of the frame where it looks biggest (kept_once.py), and put where it says it is in every frame
import argparse
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from genpoint3d.model.data import MOVI, STREET, STREET_MANY, STREET_SMALL, STREET_TRUTH
from genpoint3d.model.kept_once import NEAR, biggest, drawn, lens, pieces, points_in_world, sheets, thickness, unmissed, nearest_wins
from genpoint3d.model.matches import EVERY, Matches, fitted_moves
from genpoint3d.model.object_reader import BIG, FIRST, SKY, Objects, cut_out, located, medians, moves_said, summed
from genpoint3d.model.pi4_layers import every_move, turn_error
from genpoint3d.model.one_brain import BLOCKS, MOVI_FRAMES, PATCH, MANY_FRAMES, STREETS_UNSEEN, VAL, as_picture, brain_from, borders, centred, gathered, gathered_notes, many_clip, movi_clip, on_gpu, street_pictures, true_rays, unpainted

POLE, BUILDING, CAR = 38, 3, 5
COULD_MOVE = (1, 2, 4, 5, 6, 7, 13, 14, 22, 35, 36, 47, 104)
TILE = 8
WIDER = 0.5
SHARPER = 2
MANY_GIVEN = 6
FINE = SHARPER * PATCH
FARTHEST = 60
LEAST, TALL = 40, 40
MELTED = 0.5
WARMUP = 100
MOVED = 0.2
CHECKED = 100000
COUNTS = 200
FARTHEST_OFF, PIXEL_COUNTS, STEADY_COUNTS, NEAREST = 10, 0.05, 3, 5
AHEAD = 3
NEAR_BY, LARGELY = 3, 0.3
SLACK = 0.05
JUDGED = 10
TRAINED_LR, AVERAGED = 0.1, 0.99
LIGHT = "boxed", "kinds", "bodies", "on_mover", "ruled", "whose", "owner", "moves", "moves_known", "moving", "centres", "true_cameras", "depth", "before", "shift"
EARLY = 50, 200, 500
PLACES = "centre", "turn", "moves or not", "steady centre"
OBJECTS = "stickers", "in every frame", *PLACES
SCENE = "shapes", "lens", *PLACES
TERMS = "depth", "lens", "camera", *OBJECTS
PLACED = "kinds", "boxed", "moves", "moves_known", "moving", "centres", "true_cameras", "world_to_camera", "notes", "motion"
DEPTHS = "depth", "on movers", "lens"
TOGETHER, LOOKED_AT = 4, 2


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
    count, in_layer = len(owner), layer == 0
    pad = (int(WIDER * height), int(WIDER * width))
    b["formatted"], b["pieces"], b["owner"] = located(b), piece, owner
    f, patch = b["formatted"], (home * grid[0] + (row - pad[0]) // FINE) * grid[1] + (column - pad[1]) // FINE
    cutout = torch.searchsorted(f["cutouts"], b["whose"][name] * f["spots"] + torch.where(in_layer, patch, 0)).clamp_max(len(f["cutouts"]) - 1)
    assert (f["cutouts"][cutout] == b["whose"][name] * f["spots"] + patch)[in_layer].all(), "a sticker's pixel is on no cutout of its object"
    b["sheet"] = dict(count=count, piece=name, cutout=cutout, inside=(row - pad[0]) % FINE // SHARPER * PATCH + (column - pad[1]) % FINE // SHARPER, first=in_layer, pixel=(home, *[torch.where(in_layer, (one - side) // SHARPER, 0) for one, side in ((row, pad[0]), (column, pad[1]))]), start=-near[layer, home, row, column].log(), true=-torch.where(true_kept == kept, true_near, near)[layer, home, row, column].log(), known=(true_kept == kept)[layer, home, row, column], place=(layer, home, row, column), shape=near.shape, focal=focal, middle=middle)
    b["sheet"]["sure"] = (in_layer & b["sheet"]["known"]).nonzero()[:, 0]
    b["sheet"]["truly"] = F.pad(b["true_sharp_rays"][home, :, (row - pad[0]).clamp(0, height - 1), (column - pad[1]).clamp(0, width - 1)], (0, 1), value=1.0) * b["sheet"]["true"].exp()[:, None]
    b["sheet"]["chance"] = 1 / torch.bincount(name[b["sheet"]["sure"]], minlength=count)[name[b["sheet"]["sure"]]]
    b["bodies"] = b["whose"].unique()
    return b


# every thing's move fitted to Pi4's matched points: where the paths start (b["fit"]), and the old rule to compare with
def by_rule(b):
    depth, T = b["rest"], len(b["rest"])
    shown = torch.bincount(b["labels"][:, ::EVERY, ::EVERY].flatten(), minlength=len(b["kinds"]))
    could = (torch.isin(b["kinds"], torch.tensor(COULD_MOVE, device=depth.device)) & (shown > 0)).nonzero()[:, 0]
    b["fit"] = dict(bodies=could, moves=torch.zeros(0, T, 4, 4, device=depth.device), known=torch.zeros(0, T, dtype=torch.bool, device=depth.device))
    fitted = torch.eye(4, device=depth.device).repeat(len(b["kinds"]), T, 1, 1)
    if len(could):
        said, known, gone = fitted_moves(b, depth.exp(), b["labels"], could, torch.arange(T, device=depth.device), b["matched"], b["matched_seen"])
        b["fit"] |= dict(moves=said, known=known)
        fitted[could] = torch.where(gone[:, None, None, None], said, fitted[could])
    return fitted


# where each thing has gone since the first frame it is seen, from its true box; still things have not moved; where a thing that could move and has no box went is not known
def moves(b):
    inverse = torch.linalg.inv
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


# where the middle of each true thing is, before every frame's camera: its box's, or for what has no box, half way between the ends of what is seen of it
def centres(b):
    count, there, cameras = len(b["boxes"]), b["depth"] > 0, b["true_cameras"]
    points, names = points_in_world(b["depth"], b["rays"], cameras)[there], b["labels"][there]
    low, high = [torch.full((count, 3), start, device=points.device).scatter_reduce(0, names[:, None].expand(-1, 3), points, how) for start, how in ((torch.inf, "amin"), (-torch.inf, "amax"))]
    placed = (torch.linalg.inv(cameras)[None] @ b["boxes"])[..., :3, 3]
    lasting = placed.nanmean(1)
    placed = torch.where(placed.isfinite(), placed, torch.where(lasting.isfinite(), lasting, (low + high) / 2)[:, None])
    return torch.einsum("tij,ntj->nti", cameras[:, :3, :3], placed) + cameras[:, :3, 3]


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


def rays_through(focal, middle, size):
    row, column = torch.meshgrid(*[torch.arange(n, device=focal.device) for n in size], indexing="ij")
    return ((torch.stack([column, row], -1) - middle[:, None, None]) / focal[:, None, None]).permute(0, 3, 1, 2)


def at_scale(poses, scale):
    return torch.cat([torch.cat([poses[:, :3, :3], poses[:, :3, 3:] * scale], 2), poses[:, 3:]], 1)


# box: what the frozen brain says of a clip, saved once: its notes, depth, camera, lens and scale, Find's map and kinds, Pi4's motion notes, and in a file of its own where every second pixel of each frame is in every other frame, as Pi4 matches them
@torch.no_grad()
def seen_by_brain(brain, matches, meanings, name, given):
    ts = moments(name, given)
    b = on_gpu((movi_clip if name.startswith("f") else many_clip)(name, ts, ts))
    rays, log_depth, notes, tags, poses, scale = brain(b["start"].float(), np.arange(given), b["picture"], keep=True)
    names = gathered(tags).unique(return_inverse=True)[1]
    said = dict(notes=notes.half().cpu(), rest=(log_depth + scale.log()).cpu(), scale=scale.log().cpu(), names=names.short().cpu(), lens=lens_said(rays).cpu(), camera=torch.linalg.inv(at_scale(poses, scale)).cpu(), kinds=None if name.startswith("f") else named(brain, meanings, notes, names).cpu())
    whole = brain.geometry(b["start"].float(), BLOCKS.patch_positions(given, *[n // PATCH for n in b["picture"].shape[2:]], "cuda"))
    said["first"] = whole[:, :FIRST].half().cpu()
    said["motion"] = matches.notes(b["start"], whole, b["picture"]).half().cpu()
    return said


@torch.no_grad()
def matched(brain, matches, name, given):
    ts = moments(name, given)
    b = on_gpu((movi_clip if name.startswith("f") else many_clip)(name, ts, ts))
    whole = brain.geometry(b["start"].float(), BLOCKS.patch_positions(given, *[n // PATCH for n in b["picture"].shape[2:]], "cuda"))
    return dict(zip(("matched", "matched_seen"), [one.half().cpu() for one in matches(b["start"], whole, b["picture"], range(given))]))


# what the brain said, laid out as stickers, with the truth only to learn and to score; one scale for the whole clip comes from the truth, as in the test, on its depth and its camera alike
@torch.no_grad()
def told(folder, name, given, model):
    said = put_on(torch.load(folder / f"{name}.pt"), "cuda")
    b = (movi if name.startswith("f") else street)(name, moments(name, given))
    b["true_labels"], b["true_kinds"] = b["labels"], b["kinds"]
    b["true_cameras"] = b["world_to_camera"]
    b["centres"] = centres(b)
    b["on_mover"], b["poles"] = moves(b)[2][b["labels"]] & (b["depth"] > 0), poles_of(b)
    shift = shift_to_metres(said["rest"], b)
    b["notes"], b["motion"], b["shift"] = said["notes"], said["motion"], shift - said["scale"]
    b["before"] = said["rest"] - shift
    b["true_sharp_rays"], b["true_rays"], b["true_lens"] = b["sharp_rays"], b["rays"], lens(b["rays"])
    b["first"] = said["first"]
    grouped(b, said["names"].long(), said["kinds"])
    as_said_now(b, model)
    return b


@torch.no_grad()
def prepared(folder, name, given, model):
    b = told(folder, name, given, model) | put_on(torch.load(folder / f"{name}.matches.pt"), "cuda")
    b["by_rule"] = by_rule(b)
    if not model.matched:
        del b["fit"]
    laid_out(b)
    return b


# the camera as the model's own head says it now, and the objects cut out by Find's map
def cut_and_camera(b, model):
    b["world_to_camera"], b["cut"] = torch.linalg.inv(at_scale(model.camera(b["first"], b["notes"], b["depth"].shape[1:]), (-b["shift"]).exp())), cut_out(b)


# the depth map and the lens as the model's own head says them now
def as_said_now(b, model):
    cut_and_camera(b, model)
    depth, rays, _ = model.seen(b, model.read(b)[0])
    b["rest"], (b["rays"], b["sharp_rays"]) = depth - b["shift"], [rays_of(lens_said(rays), b["depth"].shape[1:], len(depth), sharper) for sharper in (1, SHARPER)]


# what learning needs of a clip laid out by the depth it started with: which pixel belongs to which sticker hardly changes while the depth learns
@torch.no_grad()
def kept_light(b):
    s = b["sheet"]
    b["ruled"] = moves_off(b["by_rule"], b["world_to_camera"], b)
    _, home, row, column = [one[s["sure"]] for one in s["place"]]
    sheet = dict(piece=s["piece"][s["sure"]].int(), cutout=s["cutout"][s["sure"]].int(), inside=s["inside"][s["sure"]].byte(), home=home.byte(), row=row.short(), column=column.short(), truly=s["truly"][s["sure"]])
    return {k: b[k].clone().cpu() for k in LIGHT} | {"labels": b["labels"].short().cpu(), "true_labels": b["true_labels"].short().cpu(), "true_lens": [one.cpu() for one in b["true_lens"]],
                                                     "sheet": {k: v.cpu() for k, v in sheet.items()}, "count": s["count"]}


@torch.no_grad()
def street_ready(folder, name):
    b, said = put_on(torch.load(folder / f"{name}.light.pt"), "cuda"), put_on(torch.load(folder / f"{name}.pt"), "cuda")
    b |= {k: said[k] for k in ("notes", "motion", "first")}
    b["labels"], b["true_labels"], b["true_lens"] = b["labels"].long(), b["true_labels"].long(), [one.cuda() for one in b["true_lens"]]
    size = b["depth"].shape[1:]
    b["true_rays"], b["picture"] = rays_through(*b["true_lens"], size), pictures(name, len(b["depth"]), slice(None), size)
    return b


# all that learning the shapes and the places needs of a street: nothing is said yet, the model does it all in its one pass
@torch.no_grad()
def to_learn(folder, name, model):
    b = street_ready(folder, name)
    cut_and_camera(b, model)
    return b


@torch.no_grad()
def from_light(folder, name, model):
    b = street_ready(folder, name)
    size = b["depth"].shape[1:]
    as_said_now(b, model)
    if model.matched:
        b["fit"] = put_on(torch.load(folder / f"{name}.fit.pt"), "cuda") if (folder / f"{name}.fit.pt").exists() else fitted_once(folder, name, b)
    b["formatted"], s = located(b), put_on(b["sheet"], "cuda")
    pad, (focal, middle) = [int(WIDER * SHARPER * n) for n in size], lens(b["sharp_rays"])
    at_depth_pixels = ((s["row"].long() - pad[0]) % SHARPER == SHARPER // 2) & ((s["column"].long() - pad[1]) % SHARPER == SHARPER // 2)
    s = {k: one[at_depth_pixels] for k, one in s.items()}
    home, row, column, piece = [s[k].long() for k in ("home", "row", "column", "piece")]
    every = torch.arange(len(piece), device="cuda")
    b["sheet"] = dict(count=b["count"], focal=focal, middle=middle + torch.tensor(pad[::-1], device="cuda"), piece=piece, cutout=s["cutout"].long(), inside=s["inside"].long(), first=torch.ones_like(every, dtype=torch.bool), pixel=(home, (row - pad[0]) // SHARPER, (column - pad[1]) // SHARPER), start=torch.zeros_like(s["truly"][:, 2]),
                                                   true=s["truly"][:, 2].log(), truly=s["truly"], place=(torch.zeros_like(home), home, row, column), sure=every, chance=1 / torch.bincount(piece, minlength=b["count"])[piece])
    return b


# all that the object reader and the position head need of a street, made once while the depth and the camera are held
@torch.no_grad()
def only_places(kept, folder, name, given, model):
    if not (kept / f"{name}.pt").exists():
        b, making = told(folder, name, given, model), kept / f"{name}.{threading.get_ident()}.making"
        b["moves"], b["moves_known"], b["moving"] = moves(b)
        b["formatted"] = located(b)
        torch.save({k: b[k].half().cpu() if k in ("notes", "motion") else b[k].cpu() for k in PLACED} | {"cut": put_on({k: one for k, one in b["formatted"].items() if k not in ("pixel", "which")}, "cpu")}, making); making.rename(kept / f"{name}.pt")
    b = put_on(torch.load(kept / f"{name}.pt"), "cuda")
    cut = put_on(b["cut"], "cuda")
    return b | {"cut": cut, "formatted": cut}


# all that the depth head needs of a street: it reads one frame at a time, and frames of one street are much alike, so only a few of them
def only_depth(folder, name, seed):
    said, light = torch.load(folder / f"{name}.pt", mmap=True), torch.load(folder / f"{name}.light.pt", mmap=True)
    some = np.random.default_rng(seed).permutation(len(light["depth"]))[:LOOKED_AT]
    b = {k: one[some].cuda() for k, one in (("notes", said["notes"]), ("depth", light["depth"]), ("true_labels", light["true_labels"]), ("on_mover", light["on_mover"]))}
    b["true_rays"] = rays_through(*[one[some].cuda() for one in light["true_lens"]], b["depth"].shape[1:])
    b["picture"] = pictures(name, len(light["depth"]), some, b["depth"].shape[1:])
    return b | {"true_labels": b["true_labels"].long(), "shift": light["shift"].cuda()}


# the fit is slow and hardly changes while the depth and the camera learn, so it is made once
def fitted_once(folder, name, b):
    b = b | put_on(torch.load(folder / f"{name}.matches.pt"), "cuda")
    by_rule(b)
    making = folder / f"{name}.fit.{threading.get_ident()}.making"
    torch.save(put_on(b["fit"], "cpu"), making); making.rename(folder / f"{name}.fit.pt")
    return b["fit"]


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


def pictures(name, given, some, size):
    ts = moments(name, given)[some]
    return torch.from_numpy(as_picture(np.load(MOVI / f"{name}.npy", mmap_mode="r")[ts]) if name.startswith("f") else street_pictures(name, ts, size)).cuda()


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
    b["boxes"], b["centres"], b["true_kinds_of_map"], b["kinds"] = b["boxes"][whose], b["centres"][whose], b["true_kinds"], b["true_kinds"][whose] if kinds is None else kinds
    b["true_kinds"], b["boxed"] = b["true_kinds"][whose], b["boxes"].isfinite().flatten(2).all(2).any(1)


def shift_to_metres(rest, b):
    valid = b["depth"] > 0
    return (rest[valid] - b["depth"][valid].log()).median()


def each_object(off, labels, valid):
    frames = torch.arange(len(labels), device=labels.device)[:, None, None] * (labels.max() + 1)
    return each_piece(off[valid].abs(), (labels + frames)[valid].unique(return_inverse=True)[1])


def each_piece(off, names, least=20):
    counts = torch.bincount(names).float()
    return (summed(off, names, len(counts)) / counts.clamp_min(1))[counts >= least].mean()


# how much each thing's depth is off the same in all its frames, and how much differently from frame to frame
def same_and_changing(wrong, valid, b, least=20):
    count, T = len(b["kinds"]), len(wrong)
    name = (b["labels"] * T + torch.arange(T, device=wrong.device)[:, None, None])[valid]
    many = torch.bincount(name, minlength=count * T).reshape(count, T)
    off, there = summed(wrong[valid], name, count * T).reshape(count, T) / many.clamp_min(1), many >= least
    same = (off * there).sum(1) / there.sum(1).clamp_min(1)
    return same.abs(), (off - same[:, None]).abs(), there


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


# box: every object put into every frame by the move and the camera the model says: how many pixels is it from where it truly is?
def off_in_every_frame(far, moves, b):
    s, picture = b["sheet"], b["depth"].shape[1:]
    n = len(s["sure"])
    some = s["sure"][torch.cat([torch.randint(n, (CHECKED // 2,), device=far.device), torch.searchsorted(s["chance"].cumsum(0), torch.rand(CHECKED // 2, device=far.device) * s["chance"].sum()).clamp_max(n - 1)])]
    piece, (focal, middle), (true_focal, true_middle) = s["piece"][some], lens(b["rays"]), b["true_lens"]
    put = lambda one, into: torch.einsum("ntij,nj->nti", into[piece][..., :3, :3], one) + into[piece][..., :3, 3]
    said = put(before_its_camera(far, some, s), into_cameras(moves, b["world_to_camera"], b))
    true = put(s["truly"][some], into_cameras(b["moves"], b["true_cameras"], b))
    spot = lambda one, focal, middle: one[..., :2] / one[..., 2:].clamp_min(0.5) * focal + middle
    truly = spot(true, true_focal, true_middle)
    seen = b["moves_known"][b["whose"][piece]] & (true[..., 2] > 1) & (truly >= 0).all(-1) & (truly < torch.tensor([picture[1], picture[0]], device=far.device)).all(-1)
    return (spot(said, focal, middle) - truly).norm(dim=-1).clamp_max(FARTHEST_OFF)[seen].mean()


# box: the scene as a game engine draws it: every object's shape, cut out of the depth map, at the object's own position, the nearest in front
def scene(depth, moves, cameras, rays, b, into=range(MANY_GIVEN)):
    at, body = b["points"]
    back = torch.linalg.inv(moves) @ torch.linalg.inv(cameras)
    return nearest_wins(depth[at], at, body, moves, cameras, back, rays, *lens(rays), into)


# the points of the scene: every sticker, and from each frame in turn what no sticker so far shows there
@torch.no_grad()
def points_kept(b, moves, cameras, rays):
    s, shown = b["sheet"], b["kinds"][b["labels"]] != SKY
    b["points"] = s["pixel"], b["whose"][s["piece"]]
    for t in range(len(b["labels"])):
        winner = scene(b["rest"], moves, cameras, rays, b, [t])[1][0]
        there = torch.where(winner >= 0, b["points"][1][winner], -1)
        row, column = ((there != b["labels"][t]) & shown[t]).nonzero(as_tuple=True)
        at, body = b["points"]
        b["points"] = tuple(torch.cat([one, more]) for one, more in zip(at, (torch.full_like(row, t), row, column))), torch.cat([body, b["labels"][t, row, column]])
    return b


# what truly stands at each pixel or right beside it: an outline may be a pixel off, but nothing may hang in between
def beside(depth):
    return F.unfold(torch.where(depth > 0, depth, 1e9)[:, None].log(), 3, padding=1).reshape(len(depth), 9, *depth.shape[1:])


# which true things each of our pieces is made of: those that lie mostly in it, or that it mostly shows
def made_of(b):
    valid, count = b["depth"] > 0, int(b["true_labels"].max()) + 1
    shared = torch.bincount(b["labels"][valid] * count + b["true_labels"][valid], minlength=len(b["kinds"]) * count).reshape(-1, count).float()
    return (shared > 0) & ((shared >= LARGELY * shared.sum(0)) | (shared >= LARGELY * shared.sum(1, keepdim=True)))


def around(points):
    return F.unfold(points[None].float(), 2 * NEAR_BY + 1, padding=NEAR_BY).reshape(len(points), -1, *points.shape[1:])


# how far each point of one is from the nearest point of the other that is of the same object, as a share of its distance from the camera
def to_nearest(points, others, same):
    apart = (around(others) - points[:, None]).square().sum(0).clamp_min(1e-12).sqrt()
    found = same.any(0)
    return torch.where(same, apart, torch.inf).amin(0).where(found, 0), found


# box: the loss of the shapes: every point of an object lies on the true object, as much as the depth head is sure of it (DUSt3R's confidence: where it cannot tell, it may say so for a fixed price), and every part of the true object has a point of ours; every object the same
def shapes_off(depth, sure, b):
    parts, valid = made_of(b), b["depth"] > 0

    def frame(depth, true, rays, label, thing, valid):
        rays = F.pad(rays, (0, 0, 0, 0, 0, 1), value=1.0)
        ours, truly, away = rays * depth.exp(), rays * true, torch.where(valid, true, depth.detach().exp()).clamp_min(NEAREST)
        its = parts[label].permute(2, 0, 1)
        there, things, labels = around(valid[None])[0] > 0, around(thing[None])[0].long(), around(label[None])[0].long()
        on, landed = to_nearest(ours, truly, there & its.gather(0, things))
        over, covered = to_nearest(truly, ours, parts[labels, thing])
        return (on / away).log1p(), landed, (over / away).log1p(), covered & valid

    each = [checkpoint(frame, *one, use_reentrant=False) for one in zip(depth, b["depth"], b["true_rays"], b["labels"], b["true_labels"], valid)]
    on, landed, over, covered = [torch.stack(one) for one in zip(*each)]
    landed, lifted = landed & (b["kinds"][b["labels"]] != SKY), F.softplus(sure)
    on = on * lifted.exp() - SLACK * lifted
    return sum(off[some].mean() + each_piece(off[some], names[some], COUNTS) for off, some, names in ((on, landed, b["labels"]), (over, covered, b["true_labels"]))) / 2


# box: the losses of the positions: every reasonably big object the same, what moves and what stands still half each: its centre and its turn in every frame, hidden ones too (of a thing without a true box nobody knows the whole, so it is only asked to stand still), whether it moves at all, and that a mover is not said nearer in one frame and farther in the next
def places_off(moves, centre, goes, b):
    f, cameras, true_cameras = b["formatted"], b["world_to_camera"], b["true_cameras"]
    known, start, true_moves = (b["moves_known"][f["bodies"]] & f["big"][:, None]), f["seen"].int().argmax(1), b["moves"][f["bodies"]]
    here = torch.arange(len(start), device=start.device)
    sure, known = known.any(1), known & known[here, start][:, None]
    before = torch.einsum("tij,ntj->nti", cameras[:, :3, :3], centre) + cameras[:, :3, 3]
    boxed, moving = [b[k][f["bodies"]][:, None] for k in ("boxed", "moving")]
    truly = torch.where(boxed[..., None], b["centres"][f["bodies"]], before.detach())
    away = truly.norm(dim=-1).clamp_min(NEAREST)
    half_each = lambda off, some: sum(off[some & which].sum() / (some & which).sum().clamp_min(1) for which in (moving, ~moving)) / 2
    turn = cameras[:, :3, :3] @ moves[f["bodies"]][..., :3, :3] @ cameras[start, :3, :3].mT[:, None]
    true_turn = true_cameras[:, :3, :3] @ (true_moves @ torch.linalg.inv(true_moves[here, start])[:, None])[..., :3, :3] @ true_cameras[start, :3, :3].mT[:, None]
    off = torch.where(boxed, (before - truly).norm(dim=-1), (centre - centre[here, start][:, None]).norm(dim=-1)) / away
    drift, went = torch.einsum("tij,ntj->nti", torch.linalg.inv(cameras)[:, :3, :3], before - truly), known & moving
    drift = (drift - (drift * went[..., None]).sum(1, keepdim=True) / went.sum(1).clamp_min(1)[:, None, None]).norm(dim=-1) / away
    return torch.stack([half_each(off.log1p(), known), 0.3 * half_each((turn - true_turn).flatten(2).norm(dim=-1), known),
                        0.3 * half_each(F.binary_cross_entropy_with_logits(goes, moving[:, 0].float(), reduction="none")[:, None], sure[:, None]), STEADY_COUNTS * drift[went].sum() / went.sum().clamp_min(1)])


# box: the losses of the depth head: every pixel and every object the same, what moves once more, and the direction of every pixel
def depth_off(depth, rays, b):
    valid, mover = b["depth"] > 0, b["on_mover"]
    wrong = depth - torch.where(valid, b["depth"], 1).log()
    return torch.stack([wrong[valid].abs().mean() + each_object(wrong, b["true_labels"], valid), (wrong.abs() * mover).sum() / mover.sum().clamp_min(1), (rays - b["true_rays"]).abs().mean()])


# box: the losses of the objects: each sticker's distance, and where all of it lands in the picture; and those of the positions
def stickers_off(stickers, b):
    first, of = b["sheet"]["sure"], b["whose"][b["sheet"]["piece"]]
    apart = (stickers - b["sheet"]["true"]).abs()[first]
    return apart.mean() + each_piece(apart, of[first], COUNTS)


def objects_off(stickers, moves, centre, goes, b):
    return torch.cat([torch.stack([stickers_off(stickers, b), PIXEL_COUNTS * off_in_every_frame(stickers, moves, b)]), places_off(moves, centre, goes, b)])


# box: the loss of the camera: how it turned and moved between every two frames
def camera_off(poses, b):
    gone, truly_gone = every_move(poses)[:, :3, 3], every_move(torch.linalg.inv(b["true_cameras"]))[:, :3, 3]
    return turn_error(poses, b["true_cameras"]) + (gone - truly_gone).norm(dim=-1).mean() / b["depth"][b["depth"] > 0].median()


# box: all the losses: the depth and the direction of every pixel; how the camera turned and moved between every two frames; and those of the objects
def losses(stickers, moves, centre, depth, rays, poses, goes, b):
    plain, _, lens_off = depth_off(depth, rays, b)
    return torch.cat([torch.stack([plain, lens_off, camera_off(poses, b)]), objects_off(stickers, moves, centre, goes, b)])


# how far, on average, the places of each thing's sticker are from where they truly are, carried by its move and the camera's from its own frame into every frame
def moves_off(moves, cameras, b):
    s = b["sheet"]
    piece, places = s["piece"][s["sure"]], F.pad(s["truly"][s["sure"]], (0, 1), value=1.0)
    apart, whose, count = into_cameras(moves, cameras, b) - into_cameras(b["moves"], b["true_cameras"], b), b["whose"][piece], len(b["moves"])
    off = [summed(torch.einsum("nij,nj->ni", apart[piece, t, :3], places).norm(dim=1), whose, count) / torch.bincount(whose, minlength=count) for t in range(moves.shape[1])]
    return torch.where(b["moves_known"], torch.stack(off, 1), torch.nan)[b["bodies"]]


# what hardly moves stands still
def settled(moves, centre, bodies):
    still = (centre.amax(1) - centre.amin(1)).norm(dim=-1) < MOVED
    return moves.index_copy(0, bodies, torch.where(still[:, None, None, None], torch.eye(4, device=moves.device), moves[bodies]))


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


# how far off everything is, without drawing: metres for the moves and the centres (the middle one), percent for the depths
@torch.no_grad()
def measured(model, folder, names, path):
    model.eval()
    rows = []
    for name in names:
        b = from_light(folder, name, model)
        s, f, (stickers, moves, centre, depth, rays, poses, goes) = b["sheet"], b["formatted"], model(b)
        at, cameras, valid = torch.searchsorted(f["bodies"], b["bodies"]), b["world_to_camera"], b["depth"] > 0
        true = torch.where(valid, b["depth"], 1).log()
        big, seen, moving = f["big"][at][:, None], f["seen"][at], b["moving"][b["bodies"]][:, None]
        ours, rule = moves_off(settled(moves, centre, f["bodies"]), cameras, b), b["ruled"]
        started = moves_off(b["moves"].clone().index_copy(0, f["bodies"], moves_said(f["path"], torch.eye(3, device="cuda").expand(*f["path"].shape, 3), f["seen"].int().argmax(1))), cameras, b)
        centres_off = (torch.einsum("tij,ntj->nti", cameras[:, :3, :3], centre) + cameras[:, :3, 3] - b["centres"][f["bodies"]]).norm(dim=-1)
        movers = (b["moving"][f["bodies"]] & f["big"])[:, None]
        strays = (centre - centre[:, :1]).norm(dim=-1).amax(1)[f["big"] & ~b["boxed"][f["bodies"]]]
        movers_said = lambda which: 100 * ((goes > 0) == b["moving"][f["bodies"]])[which & f["big"] & b["moves_known"][f["bodies"]].any(1)].float()
        same, changing, there = same_and_changing(depth - true, valid, b)
        there = there & b["moving"][:, None]
        on = s["sure"][b["moving"][b["whose"][s["piece"][s["sure"]]]]]
        some, of, pixels = s["piece"][s["sure"]].unique(return_inverse=True, return_counts=True)
        goer = b["moving"][b["whose"][some]][pixels >= BIG]
        whole_off = lambda said: 100 * medians((said - s["true"])[s["sure"]][:, None], of, len(some))[:, 0].abs()[pixels >= BIG]
        close = lambda off, where: 100 * (off[where].abs() < 0.05).float().mean().item()
        around = F.unfold(torch.where(valid, b["depth"], 1e9)[:, None].log(), 5, padding=2).reshape(len(true), 25, *true.shape[1:])
        home, row, column = [one[s["sure"]] for one in s["pixel"]]
        in_the_air = lambda said: 100 * ((around[home, :, row, column] - said[s["sure"]][:, None]).abs().amin(1) > 0.05).float().mean().item()
        front, winner = scene(depth, moves, cameras, b["rays"], points_kept(b, moves, cameras, b["rays"]))
        nothing, front = winner < 0, torch.where(winner < 0, 1e9, front).log()
        sure = model.seen(b, model.read(b)[0])[2] > 0
        kept = sure[b["points"][0]]
        b["points"] = tuple(one[kept] for one in b["points"][0]), b["points"][1][kept]
        sure_front, sure_winner = scene(depth, moves, cameras, b["rays"], b)
        sure_drawn = sure_winner >= 0
        sure_floats = (around - torch.where(sure_drawn, sure_front, 1e9).log()[:, None]).abs().amin(1) > 0.05
        near_front = (beside(b["depth"]) - front[:, None]).abs().amin(1)
        floats = (around - front[:, None]).abs().amin(1) > 0.05
        moment = torch.arange(seen.shape[1], device=seen.device)
        since = ((moment[:, None] - moment).abs() + 1000 * ~seen[:, None]).amin(2)
        rows.append({"scene %": close(near_front, valid), "scene of movers %": close(near_front, b["on_mover"]), "scene in the air %": 100 * floats[valid].float().mean().item(), "scene, nothing drawn %": 100 * nothing[valid].float().mean().item(), "sure %": 100 * sure[valid].float().mean().item(), "sure at edges %": 100 * sure[borders(b["depth"]) & valid].float().mean().item(), "sure on poles %": 100 * sure[(b["kinds"][b["labels"]] == POLE) & valid].float().mean().item(), "sure scene in the air %": 100 * sure_floats[valid & sure_drawn].float().mean().item(), "sure scene, nothing drawn %": 100 * (~sure_drawn)[valid].float().mean().item(), "sure depth in the air %": 100 * ((around - depth[:, None]).abs().amin(1) > 0.05)[valid & sure].float().mean().item(), "movers seen": ours[moving & big & seen], "seen, start alone": started[moving & big & seen], "hidden, start alone": started[moving & big & ~seen], "by the old rule": rule[moving & big & seen], "movers hidden": ours[moving & big & ~seen], "hidden by the old rule": rule[moving & big & ~seen], "frames from seen": since[moving & big & ~seen].float(), "still": ours[~moving & big & seen], "still by the old rule": rule[~moving & big & seen], "centres seen": centres_off[movers & f["seen"]], "centres hidden": centres_off[movers & ~f["seen"]], "no box, strays": strays, "switch of movers": goes.sigmoid()[movers[:, 0]], "switch of still": goes.sigmoid()[f["big"] & ~movers[:, 0]], "movers said to move %": movers_said(b["moving"][f["bodies"]]).mean().item(), "still said to stand %": movers_said(~b["moving"][f["bodies"]]).mean().item(),
                     "depth %": close(depth - true, valid), "before %": close(b["before"] - true, valid), "movers same %": 100 * same[there.any(1)], "movers changing %": 100 * changing[there], "on movers %": close(depth - true, b["on_mover"]), "lens %": 100 * abs((lens(b["rays"])[0] / b["true_lens"][0]).mean().item() - 1), "camera off m": moves_off(b["moves"], cameras, b)[~moving & big & seen], "before on movers %": close(b["before"] - true, b["on_mover"]), "stickers %": close(stickers - s["true"], s["sure"]), "depth there %": close(b["rest"][s["pixel"]] - s["true"], s["sure"]), "stickers in the air %": in_the_air(stickers), "depth in the air %": 100 * ((around - depth[:, None]).abs().amin(1) > 0.05)[valid].float().mean().item(), "depth there in the air %": in_the_air(b["rest"][s["pixel"]]), "stickers of movers %": close(stickers - s["true"], on), "depth of movers there %": close(b["rest"][s["pixel"]] - s["true"], on), "whole sticker off %": whole_off(stickers), "whole depth there off %": whole_off(b["rest"][s["pixel"]]), "whole sticker of movers off %": whole_off(stickers)[goer], "whole depth of movers there off %": whole_off(b["rest"][s["pixel"]])[goer]} | {f"loss {n}": v for n, v in zip(TERMS, losses(stickers, moves, centre, depth, rays, poses, goes, b).tolist())})
    model.train(); torch.save(dict(zip(names, rows)), path)
    middle = lambda k: torch.cat([row[k].flatten() for row in rows]).nanmedian().item() if torch.is_tensor(rows[0][k]) else np.nanmean([row[k] for row in rows])
    return ", ".join(f"{k} {middle(k):.3f}" if k.startswith("loss") else f"{k} {middle(k):.2f}" for k in rows[0])


@torch.no_grad()
def look(model, folder, names, given, frames, path, true=False):
    model.eval()
    rows, saved = {"stickers": [], "pixel by pixel": []}, {}
    for i, name in enumerate(names):
        b = prepared(folder, name, given, model)
        if true:
            b["world_to_camera"] = b["true_cameras"]
        s, (stickers, moves, centre, *_) = b["sheet"], model(b)
        rest, cameras = b["rest"], b["true_cameras"] if true else b["world_to_camera"]
        stickers, moves = (s["true"], b["moves"]) if true else (stickers, settled(moves, centre, b["formatted"]["bodies"]))
        log_depth, missed, nothing = composed(stickers, s["known"] | (not true), moves, b, frames)
        some = {"depth": b["depth"][frames], "labels": b["true_labels"][frames], "on_mover": b["on_mover"][frames]}
        some["could_move"] = torch.isin(b["true_kinds_of_map"], torch.tensor(COULD_MOVE, device="cuda"))[some["labels"]] & (some["depth"] > 0)
        off, rule, moving = moves_off(moves, cameras, b), moves_off(b["by_rule"], b["world_to_camera"], b), b["moving"][b["bodies"]]
        seen = b["formatted"]["seen"][torch.searchsorted(b["formatted"]["bodies"], b["bodies"])] & b["formatted"]["big"][torch.searchsorted(b["formatted"]["bodies"], b["bodies"])][:, None]
        middle_off = lambda one, where: one[where & moving[:, None]].nanmedian().item()
        said_moving = (moves[b["bodies"]] - torch.eye(4, device="cuda")).abs().flatten(1).amax(1) > 1e-4
        rows["stickers"].append(right(log_depth, some, b["poles"]) | {"missed first %": 100 * missed.float().mean().item(), "nothing drawn %": 100 * nothing.float().mean().item(), "off in every frame px": off_in_every_frame(stickers, moves, b).item(),
                                                                       "seen movers off m": middle_off(off, seen), "by the old rule": middle_off(rule, seen), "hidden movers off m": middle_off(off, ~seen), "hidden by the old rule": middle_off(rule, ~seen), "moves or not right %": 100 * (said_moving == moving)[off.isfinite().any(1)].float().mean().item()})
        rows["pixel by pixel"].append(right(rest[frames], some, b["poles"]))
        saved |= {f"{k}{i}": v.cpu().numpy() for k, v in (("stickers", log_depth), ("rest", rest[frames]), ("true", some["depth"]), ("labels", some["labels"]), ("rays", b["rays"][frames]))}
    np.savez(path, **saved)
    model.train()
    return "".join(f"\n  {how}: " + ", ".join(f"{k} {np.nanmean([r[k] for r in each]):.2f}" for k in each[0]) for how, each in rows.items())


# the depth and camera heads come trained, so they learn more gently than the new parts
def learner(model, lr, trained_lr, decay):
    ours = [p for name, p in model.named_parameters() if not name.startswith(("depth.head.", "depth.sure.", "camera."))]
    return torch.optim.AdamW([{"params": [p for p in ours if (p.ndim > 1) == wide], "weight_decay": decay if wide else 0} for wide in (True, False)] + [{"params": [*model.depth.head.parameters(), *model.depth.sure.parameters(), *model.camera.parameters()], "lr": trained_lr * lr, "weight_decay": 0}], lr=lr)


def as_pi4(brain, matched=False):
    model = Objects(matched).cuda()
    model.depth.head.load_state_dict(brain.depth.state_dict()); model.depth.sure.load_state_dict(brain.confidence.state_dict()); model.camera.head.load_state_dict(brain.camera.state_dict())
    return model


def save_all(brain, names, given, folder, places):
    model = as_pi4(brain)
    matches, meanings = Matches().cuda().eval(), kinds_of_streets()
    for name in names:
        making = folder / f"{name}.making"
        for ending, made in (("pt", lambda: seen_by_brain(brain, matches, meanings, name, given)), ("matches.pt", lambda: matched(brain, matches, name, given)), ("light.pt", lambda: kept_light(prepared(folder, name, given, model))))[:1 if places else 3]:
            if not (folder / f"{name}.{ending}").exists():
                began = time.time(); torch.save(made(), making); making.rename(folder / f"{name}.{ending}"); print(f"{name}.{ending} {time.time() - began:.1f} s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", help="learn only these, scored on them too"); p.add_argument("--learn", type=Path, help="a list of the streets to learn"); p.add_argument("--judge", type=Path, help="a list of the streets to score"); p.add_argument("--folder", type=Path, help="what the brain said of each clip"); p.add_argument("--save", action="store_true", help="only save what the brain says, of the streets of --learn or of all; a run beside this one learns from what is saved so far; with --places only what the positions need"); p.add_argument("--brain", type=Path, required=True); p.add_argument("--map", type=Path, help="grouping_loss.py's model.pt, Find as it is used now"); p.add_argument("--init", type=Path); p.add_argument("--going-on", type=Path, help="the going_on.pt of a run with the same parts learning: go on from its weights and its optimiser"); p.add_argument("--matched", action="store_true", help="the paths start from Pi4's matched points in place of the depth"); p.add_argument("--places", action="store_true", help="only the object reader and the position head learn, all else is held as --init has it"); p.add_argument("--depth", action="store_true", help="only the depth head learns, all else is held as --init has it"); p.add_argument("--objects", action="store_true", help="the object reader and its two heads learn, the depth and the camera are held as --init has them"); p.add_argument("--scene", action="store_true", help="the depth head learns by the drawn scene and by the distance of every point, the hidden ones too, the object reader and the position head by the true places; the stickers are plain code, cut out of the depth map"); p.add_argument("--movi", type=int, default=0, help="learn from this many MOVi clips in place of the streets, scored on 10 more"); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000); p.add_argument("--every", type=int, default=250); p.add_argument("--given", type=int, default=6); p.add_argument("--scored", type=int, nargs="+", default=[1, 4]); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--trained-lr", type=float, default=TRAINED_LR, help="how much of it the heads that come trained learn at"); p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    assert not (args.scene and args.matched), "--scene does not read Pi4's matches"
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); args.out.mkdir(parents=True, exist_ok=True)
    streets = sorted(f.stem for f in STREET_TRUTH.glob("scene_*.npz") if (STREET_MANY / f.name).exists() and "making" not in f.name)
    learned = args.clips or [name for name in streets if name not in STREETS_UNSEEN]
    judged = args.clips or [name for name in STREETS_UNSEEN if name in streets][:JUDGED]
    if args.movi:
        learned, judged = [name for name in sorted(f.name.split(".")[0] for f in MOVI.glob("*.pi4enc384.npy")) if name not in VAL and name[0] == "f"][:args.movi], VAL[:JUDGED]
    folder = args.folder or args.out / "clips"; folder.mkdir(exist_ok=True)
    brain = brain_from(args.brain, "cpu").eval()
    if args.save:
        kept = torch.load(args.map, map_location="cpu"); brain.map.load_state_dict(kept["map"]); brain.picture.load_state_dict(kept["picture"])
        return save_all(brain.cuda(), args.learn.read_text().split() if args.learn else [*judged, *rng.permutation(learned)], args.given, folder, args.places)
    model = as_pi4(brain, args.matched)
    del brain
    if args.learn:
        learned, judged = [one.read_text().split() for one in (args.learn, args.judge)]
    needs = [ending for ending, needed in (("pt", True), ("light.pt", not args.places), ("matches.pt", args.matched)) if needed]
    ready = lambda: [name for name in learned if all((folder / f"{name}.{ending}").exists() for ending in needs) and (STREET_TRUTH / f"{name}.npz").exists()]
    saved = ready()
    if args.init:
        told = model.load_state_dict({k: v for k, v in torch.load(args.init, map_location="cuda").items() if k in model.state_dict()}, strict=False); print("new:", told.missing_keys, flush=True)
    if args.scene:
        nn.init.zeros_(model.sticker.say[-1].weight); nn.init.zeros_(model.sticker.say[-1].bias)
        model.camera.requires_grad_(False)
    optimiser, average = learner(model, args.lr, args.trained_lr, 0 if args.clips else 0.05), AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(AVERAGED))
    warming = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda done: min(1, (done + 1) / WARMUP) * (1 if args.clips else 0.5 * (1 + np.cos(np.pi * done / args.steps))))
    if args.going_on:
        went = torch.load(args.going_on, map_location="cuda"); model.load_state_dict(went["model"]); average.load_state_dict(went["average"]); optimiser.load_state_dict(went["optimiser"])
    shown = [name for name in saved if (folder / f"{name}.light.pt").exists()][:5]
    began, said, turns, readers = time.time(), [], [], ThreadPoolExecutor(AHEAD)
    kept = args.out / "places"; kept.mkdir(exist_ok=True)
    alone = args.places or args.depth or args.objects or args.scene
    names, together = PLACES if args.places else DEPTHS if args.depth else OBJECTS if args.objects else SCENE if args.scene else TERMS, min(TOGETHER, len(saved)) if alone else 1

    def read():
        if not turns:
            turns.extend(rng.permutation(saved))
        name = turns.pop()
        return readers.submit(only_places, kept, folder, name, args.given, model) if args.places else readers.submit(only_depth, folder, name, rng.integers(2 ** 31)) if args.depth else readers.submit(to_learn if args.scene else from_light, folder, name, model)

    def off(b):
        if args.depth:
            depth, rays, _ = model.depth(b["notes"], b["picture"])
            return depth_off(depth - b["shift"], rays, b)
        if args.objects:
            return objects_off(*model.made(b, b["rest"], *model.read(b)), b)
        if args.scene:
            whole, frames, _ = model.read(b)
            depth, rays, sure = model.seen(b, whole)
            b["rest"], b["rays"] = depth.detach() - b["shift"], rays_of(lens_said(rays.detach()), depth.shape[1:], len(depth))
            b["formatted"] = located(b)
            moves, centre, goes = model.placed(b, whole, frames)
            return torch.cat([torch.stack([shapes_off(depth - b["shift"], sure, b), (rays - b["true_rays"]).abs().mean()]), places_off(moves, centre, goes, b)])
        return places_off(*model.placed(b, *model.read(b)[:2]), b) if args.places else losses(*model(b), b)

    if args.clips:
        print("step 0, judged:", measured(model, folder, judged, args.out / "judged_0.pt"), flush=True)
    waiting = deque(read() for _ in range(AHEAD))
    for step in range(1, args.steps + 1):
        for _ in range(together):
            b = waiting.popleft().result(); waiting.append(read())
            terms = off(b)
            assert terms.isfinite().all(), dict(zip(names, terms.tolist()))
            (terms.sum() / together).backward(); said.append(terms.detach())
        for part in (model.depth, model.camera, model.reader, model.position, model.sticker):
            nn.utils.clip_grad_norm_(part.parameters(), 1.0)
        optimiser.step(); warming.step(); optimiser.zero_grad(); average.update_parameters(model)
        if step % 50 == 0:
            print(f"step {step}: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(names, torch.stack(said).mean(0).tolist())) + f" ({(time.time() - began) / step:.1f} s a step, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB)", flush=True); said = []
        if step in EARLY or step % args.every == 0:
            saved = ready()
            torch.save(average.module.state_dict(), args.out / f"step{step}.pt"); torch.save({"model": model.state_dict(), "average": average.state_dict(), "optimiser": optimiser.state_dict()}, args.out / "going_on.pt")
            print(f"step {step}, {len(saved)} streets, judged:", measured(average.module, folder, judged, args.out / f"judged_{step}.pt"), flush=True)
            if not args.clips:
                print(f"step {step} learned:", measured(average.module, folder, shown, args.out / f"learned_{step}.pt"), flush=True)
    if not alone:
        print("drawn:", look(average.module, folder, judged, args.given, args.scored, args.out / "drawn.npz"), flush=True)


if __name__ == "__main__":
    main()
