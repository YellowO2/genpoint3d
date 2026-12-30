# What Pi4 and DINOv3 say of each photo when shown that photo alone, and the photo's true simple shapes, floor and huge walls included, each in its own box with the spots it is taught on: python -m genpoint3d.inputs.picture_lessons shapes <workers> <folder> <out> [<folder> <out> ...], on the processor alone, then the same with notes and no workers, on the card; for walks, together <workers> <folder> <file of names> <out> does both for the named ones, their frames read together, everything told from frame 1; alone <folder> <file of names> <out> writes only the notes, points, depths and lens of the same frames, each read by itself, and notes_alone <folder of together's pieces> <folder of alone's pieces> <out> joins the two
import importlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from transformers import DINOv3ViTModel

from genpoint3d.inputs.dinov3_notes import WEIGHTS, dinov3_notes
from genpoint3d.inputs.pi4_tokens import pi4_input, pi4_tokens, pictures_of
from genpoint3d.model.pi4_layers import Pi4Reader, published
from genpoint3d.model.shape_slots import PI4_METRES
from genpoint3d.model.simple_shapes import FORMS, SIDE, SPOTS, farther, flat_rays, form_of, knobs_away, scene_drawn, ways_of

LEAST_HALF, AGREES, TOGETHER = 1 / 24, .95, 8


def shown(frames):
    return slice(0, frames, frames // TOGETHER)


def shown_of(folder, name):
    pictures = pictures_of(folder, name)
    return pictures[shown(len(pictures))]


def some_of(spots, many):
    return spots[torch.randint(len(spots), (many,))]


# box: Pi4, frozen, shown the one photo, or all shown frames of a walk together: its notes, its own points, its own lens and its own cameras
def read_by_pi4(sights):
    reader, head = Pi4Reader().cuda().eval(), importlib.import_module("pi4_parts.heads.point").PointHead()
    head.load_state_dict({k.removeprefix("point_head."): v for k, v in published().items() if k.startswith("point_head.")})
    head.cuda().eval()
    across, read = torch.arange(384, device="cuda") - 191.5, []
    for sight in sights:
        said = pi4_tokens(reader, pi4_input(sight, 384), ("pi4motion", "pi4point"))
        rays, depth, _, _ = head(said["pi4point"], 384, 384)
        depth = depth.exp()[..., None] * PI4_METRES
        points = torch.cat([rays * depth, depth], -1)[:, 2::4, 2::4].unfold(1, 4, 4).unfold(2, 4, 4).permute(0, 1, 2, 4, 5, 3).reshape(-1, SIDE ** 2, 16, 3)
        notes = torch.cat([said[kind].reshape(-1, SIDE ** 2, 1024) for kind in ("pi4motion", "pi4point")], -1)
        lens = across.square().sum() / (across * rays[..., 0].mean(1)).sum(-1) / 384
        cameras = said["pi4camera"].cpu().clone()
        cameras[:, :3, 3] *= PI4_METRES
        read.append(dict(notes=notes.cpu(), points=points.cpu(), lens=lens.cpu(), depths=depth[:, 8::16, 8::16, 0].flatten(1).cpu(), cameras=cameras))
    return read


def read_alone(photos):
    return [{k: v[0] for k, v in one.items()} for one in read_by_pi4(pictures_of(*photo)[:1] for photo in photos)]


# box: DINOv3, frozen, shown the one photo: its notes at layer 18
def seen_by_dinov3(photos):
    model, said = DINOv3ViTModel.from_pretrained(WEIGHTS, local_files_only=True).cuda().eval(), []
    for some in batched(photos, TOGETHER):
        with torch.autocast("cuda", torch.bfloat16):
            notes = dinov3_notes(model, torch.from_numpy(np.stack(some)).cuda())
        said.append(notes["dinov3at18_"].flatten(1, 2).half().cpu())
    return torch.cat(said)


# box: Which shapes of the photo touch, and which of those are stuck together
def pairs_of(scene, bodies):
    one_look = np.equal(*scene["look"][scene["pairs"]].T)
    pairs = torch.from_numpy(np.column_stack([scene["pairs"] + 1, np.where(scene["stuck"], 1 + one_look, 0)])).long()
    pairs = pairs[torch.isin(pairs[:, :2], bodies).all(1)]
    return torch.cat([torch.searchsorted(bodies, pairs[:, :2].contiguous()), pairs[:, 2:]], 1)


# box: The true shapes of one photo, drawn on the processor, the floor as a disc as wide as what is seen of it
@torch.no_grad()
def lessons_of(folder, name, seed, frame=0, known=()):
    torch.manual_seed(seed)
    scene = np.load(folder / f"{name}.scene.npz")
    labels = torch.from_numpy(scene["labels"])[frame].flatten().long()
    bodies = labels[labels > 0].unique()
    knobs, turns, shifts = (torch.from_numpy(scene[k]).float()[bodies - 1] for k in ("knobs", "turns", "shifts"))
    turns, shifts = turns.view(len(bodies), -1, 3, 3), shifts.view(len(bodies), -1, 3)
    turns, shifts = turns[:, frame % turns.shape[1]], shifts[:, frame % shifts.shape[1]]
    camera = torch.from_numpy(scene["extrinsics"]).float()[frame]
    turns, shifts = camera[:3, :3] @ turns, shifts @ camera[:3, :3].T + camera[:3, 3]
    huge = torch.from_numpy(scene["group"])[bodies - 1] == 0
    true_lens = float(scene["intrinsics"][frame, 0, 0] / scene["hw"][1])
    flat = flat_rays("cpu")
    rays = torch.cat([flat.flatten(0, 1), flat.mean(1)]) / true_lens
    ways = ways_of(rays)
    hit, far, passed, _ = scene_drawn([knobs, turns, shifts], ways)
    first = torch.where(hit, far, torch.inf).min(0)
    first = torch.where(first.values.isfinite(), first.indices, -1)
    looked_at = torch.where(labels > 0, torch.searchsorted(bodies, labels.clamp_min(1)), -1)
    agrees = (first[-SIDE ** 2:] == looked_at).float().mean().item()
    depths = torch.from_numpy(scene["depths"])[frame].float().flatten()
    centres = nn.functional.pad(rays[-SIDE ** 2:], (0, 1), value=1.) * depths[:, None]
    fine, ways, hit, far, passed = first[:-SIDE ** 2], ways[:-SIDE ** 2], hit[:, :-SIDE ** 2], far[:, :-SIDE ** 2], passed[:, :-SIDE ** 2]
    made = []
    for k in range(len(bodies)):
        if bodies[k] in known:
            continue
        met = torch.cat([(far[k, :, None] * ways)[fine == k], centres[looked_at == k]])
        middle, half, own, stands = (met.amin(0) + met.amax(0)) / 2, .75 * (met.amax(0) - met.amin(0)).amax(), knobs[k].clone(), shifts[k]
        if huge[k]:
            assert form_of(own[None]) == FORMS.index("disc")
            middle = stands = middle - ((middle - stands) @ turns[k][:, 2]) * turns[k][:, 2]
            reach = (met - middle).norm(dim=-1).amax()
            half, own[:2] = 1.5 * reach, 2 * (reach - own[4])
        half = half.maximum(middle.norm() * LEAST_HALF / true_lens / 2)
        eye, own[[0, 1, 2, 4]] = -middle / half, own[[0, 1, 2, 4]] / half
        shape = [x[None] for x in (own, turns[k], (stands - middle) / half)]
        met = (met - middle) / half
        square = hit[k].view(SIDE, SIDE, 4, 4).permute(0, 2, 1, 3).reshape(1, 1, 4 * SIDE, 4 * SIDE).float()
        beside = ~hit[k] & (nn.functional.max_pool2d(square, 3, 1, 1)[0, 0].view(SIDE, 4, SIDE, 4).permute(0, 2, 1, 3).flatten() > 0)
        past = ((passed[k, :, None] * ways)[beside] - middle) / half
        near = some_of(met, SPOTS // 2)
        near = near + .05 * torch.randn_like(near) * farther(near[None], eye[None])[0, :, None]
        before = eye + (some_of(met, SPOTS // 8) - eye) * torch.rand(SPOTS // 8, 1)
        room = torch.rand(SPOTS // 4, 3) * 2 - 1
        spots = torch.cat([near, before, room, some_of(past if len(past) else near, SPOTS // 8)])
        made.append(dict(body=bodies[k], knobs=own, turns=turns[k], at=shape[2][0], middle=middle, half=half, huge=huge[k], seen=(looked_at == k).sum(), spots=torch.cat([spots, knobs_away(shape, spots[None])[0, :, None]], -1)))
    return {k: torch.stack([one[k] for one in made]).numpy() for k in made[0]}, dict(true_lens=true_lens, agrees=agrees, looks=looked_at.numpy(), depths=depths.numpy(), pairs=pairs_of(scene, bodies).numpy())


# box: How each shape stands in every shown frame, in frame 1's camera, and how much of it is seen there
def stands_of(scene, made, seen, told_in):
    bodies, shapes = made["body"] - 1, np.arange(len(told_in))
    turns, shifts = (np.broadcast_to(scene[k][bodies].reshape(len(bodies), -1, *size), (len(bodies), len(scene["labels"]), *size))[:, shown(len(scene["labels"]))].astype(np.float32) for k, size in (("turns", (3, 3)), ("shifts", (3,))))
    moved = turns @ turns[shapes, told_in][:, None].swapaxes(-1, -2)
    own = made["middle"] + made["at"] * made["half"][:, None] - shifts[shapes, told_in]
    return dict(turned=moved @ made["turns"][:, None], stands=shifts + (moved @ own[:, None, :, None])[..., 0], seen_in=seen[:, bodies + 1].T, told_in=told_in)


# box: The true shapes of a walk, told from frame 1, those it does not see from the shown frame that sees them best, as they stand then
@torch.no_grad()
def walk_of(folder, name, seed):
    scene = np.load(folder / f"{name}.scene.npz")
    frames = range(len(scene["labels"]))[shown(len(scene["labels"]))]
    labels = scene["labels"][frames].reshape(TOGETHER, -1)
    seen = np.stack([np.bincount(one, minlength=len(scene["knobs"]) + 1) for one in labels])
    bodies = np.flatnonzero(seen[:, 1:].any(0)) + 1
    first, told = lessons_of(folder, name, seed)
    best, made = np.where(seen[0] > 0, 0, seen.argmax(0))[bodies], [first]
    for k in np.unique(best[best > 0]):
        frame = frames[k]
        later, _ = lessons_of(folder, name, seed, frame, np.setdiff1d(labels[k], bodies[best == k]))
        turn, shift = scene["extrinsics"][frame, :3, :3].astype(np.float32), scene["extrinsics"][frame, :3, 3].astype(np.float32)
        later["spots"][..., :3] = later["spots"][..., :3] @ turn
        made.append(later | dict(turns=turn.T @ later["turns"], at=later["at"] @ turn, middle=(later["middle"] - shift) @ turn))
    made = {k: np.concatenate([one[k] for one in made]) for k in first}
    order = made["body"].argsort()
    assert (made["body"][order] == bodies).all()
    looks = np.where(labels > 0, np.searchsorted(bodies, labels), -1)
    made = {k: v[order] for k, v in made.items()}
    return made | dict(seen=seen.sum(0)[bodies]) | stands_of(scene, made, seen, best), told | dict(looks=looks, depths=scene["depths"][frames].reshape(TOGETHER, -1).astype(np.float32), pairs=pairs_of(scene, torch.from_numpy(bodies)).numpy())


# box: The true shapes brought to the size Pi4 reads the photo at
def written_down(names, read, beside, shapes, pictures, out):
    kept = {k: torch.from_numpy(np.concatenate([one[k] for one in shapes])) for k in shapes[0]}
    looks, depths = (torch.from_numpy(np.stack([one[k] for one in pictures])) for k in ("looks", "depths"))
    scales = torch.stack([(one["depths"] / depth)[look >= 0].median() for one, depth, look in zip(read, depths, looks)])
    kept["picture"] = torch.arange(len(names)).repeat_interleave(torch.tensor([len(one["seen"]) for one in shapes]))
    kept["middle"], kept["half"], kept["spots"] = kept["middle"] * scales[kept["picture"], None], kept["half"] * scales[kept["picture"]], kept["spots"].half()
    if "stands" in kept:
        kept["stands"] = kept["stands"] * scales[kept["picture"], None, None]
    agrees = torch.tensor([one["agrees"] for one in pictures])
    kept |= {"lens": torch.stack([one["lens"] for one in read]), "true_lens": torch.tensor([one["true_lens"] for one in pictures])}
    firsts = torch.searchsorted(kept["picture"], torch.arange(len(names)))
    kept["pairs"] = torch.cat([torch.from_numpy(one["pairs"]) + torch.tensor([first, first, 0]) for one, first in zip(pictures, firsts.tolist())])
    kept |= dict(names=names, looks=looks, dinov3=beside) | {k: torch.stack([one[k] for one in read]) for k in ("points", "notes", "cameras")}
    torch.save(kept, out)
    off = (kept["lens"].T / kept["true_lens"]).log()
    print(f"{out}: Pi4's lens over the true one: middle {off.median().exp():.2f}, spread {(off - off.median()).abs().median().exp():.2f} times, worst {off.abs().max().exp():.2f} times")
    print(f"{kept['huge'].sum()} floors and huge walls, {(~kept['huge']).sum()} other shapes | the drawn true scene meets the same shape as the photo's labels: middle {agrees.median():.3f}, worst {agrees.min():.3f}, pictures under {AGREES}: {(agrees < AGREES).sum()} | most shapes in a picture {kept['picture'].bincount().max()} | {out.stat().st_size / 2**30:.1f} GB", flush=True)


def pieces_of(places):
    return [(folder, sorted(f.name.removesuffix(".scene.npz") for f in folder.glob("*.scene.npz")), out) for folder, out in batched(map(Path, places), 2)]


# box: The true shapes of every photo, on the processor alone, kept beside where the notes will go
def shapes(many, *places):
    began, pieces = time.time(), pieces_of(places)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(int(many), get_context("fork")) as workers:
        for folder, names, out in pieces:
            torch.save(list(workers.map(lessons_of, [folder] * len(names), names, [int(name[1:]) for name in names], chunksize=4)), out.with_suffix(".shapes"))
            print(f"{out}: shapes boxed {time.time() - began:.0f}s", flush=True)


# box: The true shapes of each walk, and the notes of its frames, read together by Pi4 and each alone by DINOv3
@torch.no_grad()
def together(many, folder, names, out):
    began, folder, names = time.time(), Path(folder), Path(names).read_text().split()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(int(many), get_context("fork")) as workers:
        said = list(workers.map(walk_of, [folder] * len(names), names, [int(name[1:]) for name in names], chunksize=4))
    print(f"shapes boxed {time.time() - began:.0f}s", flush=True)
    photos = [(folder, name) for name in names]
    read = read_by_pi4(shown_of(*photo) for photo in photos)
    beside = seen_by_dinov3(picture for photo in photos for picture in shown_of(*photo)).unflatten(0, (len(names), TOGETHER))
    written_down(names, read, beside, *zip(*said, strict=True), Path(out))
    print(f"written {time.time() - began:.0f}s", flush=True)


# box: Only Pi4's notes, points, depths and lens of the same frames, each read by itself
@torch.no_grad()
def alone(folder, names, out):
    began, folder, names = time.time(), Path(folder), Path(names).read_text().split()
    read = read_by_pi4(picture[None] for name in names for picture in shown_of(folder, name))
    torch.save(dict(names=names) | {k: torch.cat([one[k] for one in read]).unflatten(0, (len(names), TOGETHER)) for k in ("notes", "points", "depths", "lens")}, out)
    print(f"{out}: {len(read)} frames, each read by itself {time.time() - began:.0f}s", flush=True)


# box: The walk's lessons with every frame's notes read by itself, and all brought to the size Pi4 reads frame 1 at by itself
@torch.no_grad()
def notes_alone(walks, frames, out):
    walks, frames = Path(walks), Path(frames)
    for piece in sorted(walks.glob("*.pt")):
        kept, own = (torch.load(folder / piece.name, weights_only=False, mmap=True) for folder in (walks, frames))
        assert kept["names"] == own["names"]
        sizes = (own["points"][:, 0, ..., 2] / kept["points"][:, 0, ..., 2]).flatten(1).median(1).values
        cameras, by_shape = kept["cameras"].clone(), sizes[kept["picture"]]
        cameras[..., :3, 3] *= sizes[:, None, None]
        torch.save(kept | dict(notes=own["notes"], cameras=cameras, points=kept["points"] * sizes[:, None, None, None, None], middle=kept["middle"] * by_shape[:, None], half=kept["half"] * by_shape, stands=kept["stands"] * by_shape[:, None, None]), Path(out) / piece.name)
        print(f"{piece.name}: frame 1 read by itself over read in the walk {sizes.min():.2f} {sizes.median():.2f} {sizes.max():.2f} times", flush=True)


@torch.no_grad()
def notes(*places):
    began, pieces, start = time.time(), pieces_of(places), 0
    lessons = [torch.load(out.with_suffix(".shapes"), weights_only=False) for _, _, out in pieces]
    photos = [(folder, name) for folder, names, _ in pieces for name in names]
    read = read_alone(photos)
    print(f"{len(photos)} photos, each read alone by Pi4 {time.time() - began:.0f}s", flush=True)
    beside = seen_by_dinov3(pictures_of(*photo)[0] for photo in photos)
    print(f"and by DINOv3 {time.time() - began:.0f}s", flush=True)
    for (_, names, out), said in zip(pieces, lessons):
        mine = slice(start, start + len(names))
        written_down(names, read[mine], beside[mine].clone(), *zip(*said, strict=True), out)
        start += len(names)
    print(f"written {time.time() - began:.0f}s", flush=True)


if __name__ == "__main__":
    dict(shapes=shapes, notes=notes, together=together, alone=alone, notes_alone=notes_alone)[sys.argv[1]](*sys.argv[2:])
