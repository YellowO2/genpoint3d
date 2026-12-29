# What Pi4 and DINOv3 say of each photo when shown that photo alone, and the photo's true simple shapes, floor and huge walls included, each in its own box with the spots and the answers it is taught on: python -m genpoint3d.inputs.picture_lessons <folder> <out>
import importlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from transformers import DINOv3ViTModel

from genpoint3d.inputs.dinov3_notes import WEIGHTS, dinov3_notes
from genpoint3d.inputs.pi4_tokens import pi4_input, pi4_tokens, pictures_of
from genpoint3d.model.pi4_layers import Pi4Reader, published
from genpoint3d.model.shape_slots import PI4_METRES
from genpoint3d.model.simple_shapes import AS_GOOD, FORMS, SIDE, SPOTS, farther, flat_rays, form_of, kind_starts, knobs_away, scene_drawn, slid_on, starts, ways_of

HUGE, LEAST_HALF, TOGETHER, AGREES = 1.4, 1 / 24, 1024, .95


def some_of(spots, many):
    return spots[torch.randint(len(spots), (many,), device="cuda")]


# box: Pi4, frozen, shown the one photo: its notes, its own points and its own lens
def read_alone(folder, names):
    reader, head = Pi4Reader().cuda().eval(), importlib.import_module("pi4_parts.heads.point").PointHead()
    head.load_state_dict({k.removeprefix("point_head."): v for k, v in published().items() if k.startswith("point_head.")})
    head.cuda().eval()
    across, read = torch.arange(384, device="cuda") - 191.5, []
    for name in names:
        said = pi4_tokens(reader, pi4_input(pictures_of(folder, name)[:1], 384), ("pi4motion", "pi4point"))
        rays, depth, _, _ = head(said["pi4point"], 384, 384)
        depth = depth.exp()[..., None] * PI4_METRES
        points = torch.cat([rays * depth, depth], -1)[0, 2::4, 2::4].unfold(0, 4, 4).unfold(1, 4, 4).permute(0, 1, 3, 4, 2).reshape(SIDE ** 2, 16, 3)
        notes = torch.cat([said[kind].reshape(SIDE ** 2, 1024) for kind in ("pi4motion", "pi4point")], -1)
        read.append(dict(notes=notes.cpu(), points=points.cpu(), lens=(across.square().sum() / (across * rays[0, ..., 0].mean(0)).sum()).item() / 384, depths=depth[0, 8::16, 8::16, 0]))
    return read


# box: DINOv3, frozen, shown the one photo: its notes at layer 18
def seen_by_dinov3(folder, names):
    model, said = DINOv3ViTModel.from_pretrained(WEIGHTS, local_files_only=True).cuda().eval(), []
    for some in np.array_split(names, math.ceil(len(names) / 8)):
        with torch.autocast("cuda", torch.bfloat16):
            notes = dinov3_notes(model, torch.from_numpy(np.stack([pictures_of(folder, name)[0] for name in some])).cuda())
        said.append(notes["dinov3at18_"].flatten(1, 2).half().cpu())
    return torch.cat(said)


def lessons_of(folder, name, pi4_depths):
    scene = np.load(folder / f"{name}.scene.npz")
    labels = torch.from_numpy(scene["labels"]).cuda().flatten().long()
    scale = (pi4_depths.flatten() / torch.from_numpy(scene["depths"]).cuda().flatten())[labels > 0].median()
    bodies = labels[labels > 0].unique()
    knobs, turns, shifts = (torch.from_numpy(scene[k]).cuda().float()[bodies - 1] for k in ("knobs", "turns", "shifts"))
    turns, shifts = turns.view(len(bodies), -1, 3, 3)[:, 0], shifts.view(len(bodies), -1, 3)[:, 0]
    knobs[:, [0, 1, 2, 4]] *= scale
    shifts = shifts * scale
    huge = (knobs[:, :3] + 2 * knobs[:, 4:5]).norm(dim=-1) > HUGE * shifts.norm(dim=-1)
    true_lens = scene["intrinsics"][0, 0, 0] / scene["hw"][1]
    flat = flat_rays()
    rays = torch.cat([flat.flatten(0, 1), flat.mean(1)]) / true_lens
    ways = ways_of(rays)
    hit, far, passed, first = scene_drawn([knobs, turns, shifts], ways)
    looked_at = torch.where(labels > 0, torch.searchsorted(bodies, labels.clamp_min(1)), -1)
    agrees = (first[-SIDE ** 2:] == looked_at).float().mean().item()
    depths = torch.from_numpy(scene["depths"]).cuda().flatten() * scale
    centres = nn.functional.pad(rays[-SIDE ** 2:], (0, 1), value=1.) * depths[:, None]
    fine, ways, hit, far, passed = first[:-SIDE ** 2], ways[:-SIDE ** 2], hit[:, :-SIDE ** 2], far[:, :-SIDE ** 2], passed[:, :-SIDE ** 2]
    made = []
    for k in range(len(bodies)):
        met = torch.cat([(far[k, :, None] * ways)[fine == k], centres[looked_at == k]])
        if huge[k]:
            middle = met.median(0).values
            half = 1.5 * (met - middle).norm(dim=-1).median()
        else:
            middle, half = (met.amin(0) + met.amax(0)) / 2, .75 * (met.amax(0) - met.amin(0)).amax()
        half = half.maximum(middle.norm() * LEAST_HALF / true_lens / 2)
        eye, own = -middle / half, knobs[k].clone()
        own[[0, 1, 2, 4]] /= half
        shape = [x[None] for x in (own, turns[k], (shifts[k] - middle) / half)]
        met = (met - middle) / half
        square = hit[k].view(SIDE, SIDE, 4, 4).permute(0, 2, 1, 3).reshape(1, 1, 4 * SIDE, 4 * SIDE).float()
        beside = ~hit[k] & (nn.functional.max_pool2d(square, 3, 1, 1)[0, 0].view(SIDE, 4, SIDE, 4).permute(0, 2, 1, 3).flatten() > 0)
        past = ((passed[k, :, None] * ways)[beside] - middle) / half
        near = some_of(met, SPOTS // 2)
        near = near + .05 * torch.randn_like(near) * farther(near[None], eye[None])[0, :, None]
        before = eye + (some_of(met, SPOTS // 8) - eye) * torch.rand(SPOTS // 8, 1, device="cuda")
        room = torch.rand(SPOTS // 4, 3, device="cuda") * 2 - 1
        spots = torch.cat([near, before, room, some_of(past if len(past) else near, SPOTS // 8)])
        made.append(dict(knobs=own, turns=turns[k], at=shape[2][0], middle=middle, half=half, huge=huge[k], seen=(looked_at == k).sum(), spots=torch.cat([spots, knobs_away(shape, spots[None])[0, :, None]], -1)))
    return {k: torch.stack([one[k] for one in made]) for k in made[0]}, dict(true_lens=float(true_lens), agrees=agrees, looks=looked_at)


@torch.no_grad()
def main(folder, out, *few):
    began, names = time.time(), sorted(f.name.removesuffix(".scene.npz") for f in folder.glob("*.scene.npz"))
    names = names[:int(few[0])] if few else names
    torch.manual_seed(0)
    read = read_alone(folder, names)
    print(f"{len(names)} photos, each read alone by Pi4 {time.time() - began:.0f}s", flush=True)
    beside = seen_by_dinov3(folder, names)
    print(f"and by DINOv3 {time.time() - began:.0f}s", flush=True)
    shapes, pictures = zip(*(lessons_of(folder, name, one["depths"]) for name, one in zip(names, read)))
    print(f"their shapes boxed {time.time() - began:.0f}s", flush=True)
    data = {k: torch.cat([one[k] for one in shapes]) for k in shapes[0]}
    data["picture"] = torch.arange(len(names), device="cuda").repeat_interleave(torch.tensor([len(one["seen"]) for one in shapes], device="cuda"))
    agrees = torch.tensor([one["agrees"] for one in pictures])
    built, eyes = [data[k] for k in ("knobs", "turns", "at")], -data["middle"] / data["half"][:, None]
    with torch.enable_grad():
        (slid, fits), (by_kind, kind_fits) = [map(torch.cat, zip(*(slid_on(data["spots"][some], eyes[some], [x[some] for x in built], begin) for some in torch.arange(len(eyes), device="cuda").split(TOGETHER)))) for begin in (starts, kind_starts)]
    best, form = fits.amax(-1), form_of(data["knobs"])
    print(f"the starts slid on {time.time() - began:.0f}s | each kind's own start slid on, middle and worst hundredth: " + ", ".join(f"{name} {own.median():.3f} {own.quantile(.01):.3f}" for j, name in enumerate(FORMS) if len(own := kind_fits[form == j, j])), flush=True)
    data |= dict(fitted_by_kind=by_kind, fitted=slid, right=fits > best[:, None] - AS_GOOD, spots=data["spots"].half())
    kept = {k: v.cpu() for k, v in data.items()} | {"lens": torch.tensor([one["lens"] for one in read]), "true_lens": torch.tensor([one["true_lens"] for one in pictures])}
    kept |= dict(names=names, looks=torch.stack([one["looks"] for one in pictures]).cpu(), fits=best.cpu(), points=torch.stack([one["points"] for one in read]), notes=torch.stack([one["notes"] for one in read]), dinov3=beside)
    torch.save(kept, out)
    off = (kept["lens"] / kept["true_lens"]).log()
    print(f"Pi4's lens for the one photo over the true one: middle {off.median().exp():.2f}, spread {(off - off.median()).abs().median().exp():.2f} times, worst {off.abs().max().exp():.2f} times")
    for title, some in (("floor and huge", data["huge"]), ("rest", ~data["huge"])):
        print(f"{title}: {some.sum()} shapes, best of ten starts slid on {best[some].mean():.3f}, worst hundredth {best[some].quantile(.01):.3f}")
    print(f"the drawn true scene meets the same shape as the photo's labels: middle {agrees.median():.3f}, worst {agrees.min():.3f}, pictures under {AGREES}: {(agrees < AGREES).sum()} | most shapes in a picture {data['picture'].bincount().max()} | {time.time() - began:.0f}s, {out.stat().st_size / 2**30:.1f} GB")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
