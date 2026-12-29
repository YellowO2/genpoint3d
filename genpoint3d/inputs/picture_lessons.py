# One photo's true simple shapes, floor and huge walls included, each in its own box, with the spots and the answers it is taught on: python -m genpoint3d.inputs.picture_lessons <folder> <out>
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from genpoint3d.model.pi4_layers import published
from genpoint3d.model.simple_shapes import AS_GOOD, SIDE, SPOTS, farther, flat_rays, knobs_away, scene_drawn, shape_of, slid_on, ways_of

HUGE, LEAST_HALF, TOGETHER, AGREES = 1.4, 1 / 24, 1024, .95


def some_of(spots, many):
    return spots[torch.randint(len(spots), (many,), device="cuda")]


def pi4_points(folder, names):
    head = importlib.import_module("pi4_parts.heads.point").PointHead()
    head.load_state_dict({k.removeprefix("point_head."): v for k, v in published().items() if k.startswith("point_head.")})
    head.cuda().eval()
    for name in names:
        rays, depth, _, _ = head(torch.from_numpy(np.load(folder / f"{name}.pi4point384.npy")).reshape(-1, SIDE ** 2, 1024)[:1].cuda(), 384, 384)
        depth = depth.exp()[..., None]
        yield torch.cat([rays * depth, depth], -1)[0, 2::4, 2::4].unfold(0, 4, 4).unfold(1, 4, 4).permute(0, 1, 3, 4, 2).reshape(SIDE ** 2, 16, 3)


def lessons_of(folder, name):
    scene, (pi4_lens, scale) = np.load(folder / f"{name}.scene.npz"), np.load(folder / f"{name}.pi4lens.npy")
    labels = torch.from_numpy(scene["labels"]).cuda().flatten().long()
    bodies = labels[labels > 0].unique()
    knobs, turns, shifts = (torch.from_numpy(scene[k]).cuda().float()[bodies - 1] for k in ("knobs", "turns", "shifts"))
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
    return {k: torch.stack([one[k] for one in made]) for k in made[0]}, dict(lens=float(pi4_lens), true_lens=float(true_lens), agrees=agrees, looks=looked_at)


@torch.no_grad()
def main(folder, out, *few):
    began, names = time.time(), sorted(f.name.removesuffix(".scene.npz") for f in folder.glob("*.scene.npz"))
    names = names[:int(few[0])] if few else names
    torch.manual_seed(0)
    shapes, pictures = zip(*(lessons_of(folder, name) for name in names))
    print(f"{len(names)} pictures, their shapes boxed {time.time() - began:.0f}s", flush=True)
    data = {k: torch.cat([one[k] for one in shapes]) for k in shapes[0]}
    data["picture"] = torch.arange(len(names), device="cuda").repeat_interleave(torch.tensor([len(one["seen"]) for one in shapes], device="cuda"))
    agrees = torch.tensor([one["agrees"] for one in pictures])
    built, eyes = [data[k] for k in ("knobs", "turns", "at")], -data["middle"] / data["half"][:, None]
    with torch.enable_grad():
        slid, fits = map(torch.cat, zip(*(slid_on(data["spots"][some], eyes[some], [x[some] for x in built]) for some in torch.arange(len(eyes), device="cuda").split(TOGETHER))))
    best = fits.amax(-1)
    data |= dict(fitted=slid, right=fits > best[:, None] - AS_GOOD, spots=data["spots"].half())
    kept = {k: v.cpu() for k, v in data.items()} | {k: torch.tensor([one[k] for one in pictures]) for k in ("lens", "true_lens")}
    kept |= dict(names=names, looks=torch.stack([one["looks"] for one in pictures]).cpu(), fits=best.cpu(), points=torch.stack(list(pi4_points(folder, names))).cpu())
    kept["notes"] = torch.stack([torch.cat([torch.from_numpy(np.load(folder / f"{name}.{kind}.npy")).reshape(-1, SIDE ** 2, 1024)[0] for kind in ("pi4motion384", "pi4point384")], -1).half() for name in names])
    torch.save(kept, out)
    for title, some in (("floor and huge", data["huge"]), ("rest", ~data["huge"])):
        print(f"{title}: {some.sum()} shapes, best of ten starts slid on {best[some].mean():.3f}, worst hundredth {best[some].quantile(.01):.3f}")
    print(f"the drawn true scene meets the same shape as the photo's labels: middle {agrees.median():.3f}, worst {agrees.min():.3f}, pictures under {AGREES}: {(agrees < AGREES).sum()} | most shapes in a picture {data['picture'].bincount().max()} | {time.time() - began:.0f}s, {out.stat().st_size / 2**30:.1f} GB")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
