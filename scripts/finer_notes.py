import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from genpoint3d.model.data import MOVI, listed
from genpoint3d.model.shape_slots import FRAMES, MASK, MOVES_FAR, first_seen, moves_over, to_gpu, true_masks, turn_from_6d, turned_since, turning_error_between
from scripts.look_where_check import ClipsInMetres, camera_path, landing

POINTS, SPREAD_POINTS, TURNS, CLOSER, SHARED, FLOOR = 256, 128, 2048, (0.2, 0.07), 0.3, 0.1
SIDES = dict(under_30=(0, 30), over_30=(30, 384), over_70=(70, 384), from_15_to_30=(15, 30), from_30_to_60=(30, 60))


def arms_of(name, sizes):
    grids = {f"notes{size}": torch.from_numpy(np.load(MOVI / f"{name}.pi4motion{size}.npy")).cuda().float().permute(0, 3, 1, 2) for size in sizes}
    if "notes768" in grids:
        grids["notes768_averaged"] = F.avg_pool2d(grids["notes768"], 2)
    return grids


def at_points(maps, at):
    return F.grid_sample(maps, at, align_corners=False)


def shown(truth, at, front, inside):
    bodies = torch.arange(len(at), device=at.device)
    cell = ((at + 1) / 2 * MASK).long().clamp(0, MASK - 1)
    own = true_masks(truth, bodies)[bodies[:, None, None], torch.arange(FRAMES, device=at.device)[:, None], cell[..., 1], cell[..., 0]]
    return own & (front > 0)[..., 0] & inside[..., 0]


def point_notes_spread_over_frames(notes, truth, camera):
    at, _, front, inside = landing(truth["points"][:-1, :SPREAD_POINTS], truth["turns"][:-1], truth["shifts"][:-1], camera)
    kept = shown(truth, at, front, inside)
    read = at_points(notes, at.transpose(0, 1)).permute(2, 0, 3, 1) * kept[..., None]
    off = (read - read.sum(1, keepdim=True) / kept.sum(1)[:, None, :, None].clamp_min(1))[kept]
    return off.T @ off, len(off)


def evened(spread):
    size, way = torch.linalg.eigh(spread)
    return way / (size + FLOOR * size.mean()).sqrt() @ way.T


def likeness_maps(notes, at, first):
    here = at_points(notes[first][None], at[None, None])[0, :, 0].T
    middle = here.mean(0)
    cells = F.normalize(notes - middle[:, None, None], dim=1).flatten(2)
    return torch.einsum("pc,tcn->ptn", F.normalize(here - middle, dim=-1), cells).unflatten(-1, notes.shape[-2:])


def likeness(maps, points, turns, shifts, camera):
    at, _, front, inside = landing(points.expand(len(turns), -1, -1), turns, shifts.expand(len(turns), -1, -1), camera)
    there = at_points(maps.flatten(0, 1)[:, None], at.permute(2, 1, 0, 3).flatten(0, 1)[:, :, None])[:, 0, :, 0].unflatten(0, maps.shape[:2])
    facing = ((front > 0) & inside)[..., 0].permute(2, 1, 0)
    alike = (there * facing).sum(0) / facing.sum(0).clamp_min(1)
    return alike.masked_fill(facing.float().mean(0) <= SHARED, -1)


def searched(maps, points, anchor, shifts, camera):
    frames = torch.arange(FRAMES, device="cuda")
    best = torch.eye(3, device="cuda").expand(FRAMES, -1, -1)
    for wide in (None, *CLOSER):
        six = torch.randn(TURNS, FRAMES, 6, device="cuda")
        tries = turn_from_6d(six) if wide is None else turn_from_6d(torch.eye(3, device="cuda")[:2].flatten() + wide * six) @ best
        tries[0] = best
        alike = likeness(maps, points, tries @ anchor, shifts, camera)
        found = alike.argmax(-1)
        best = tries[found, frames]
    return best, alike[frames, found]


def searched_clip(name, arms, truth, camera):
    groups, made = torch.nonzero(moves_over(truth["shifts"][:-1], MOVES_FAR))[:, 0], []
    at, _, front, inside = landing(truth["points"][:-1], truth["turns"][:-1], truth["shifts"][:-1], camera)
    seen_points, facing = shown(truth, at, front, inside), ((front > 0) & inside)[..., 0]
    for body, start, count in zip(groups, first_seen(truth, groups), true_masks(truth, groups).sum((-1, -2))):
        some = torch.nonzero(seen_points[body, start])[:, 0][:POINTS]
        if not len(some):
            print(f"{name} body {body.item()} has no point on its own mask at first sight", flush=True)
            continue
        points, shifts, anchor = truth["points"][body, some], truth["shifts"][body], truth["turns"][body, start]
        truly = turned_since(truth["turns"][body][None], start[None])[0]
        still = torch.eye(3, device="cuda").expand_as(truly)
        row = dict(clip=name, body=body, first=start, side=torch.minimum(count, count[start]).float().sqrt() * 384 / MASK, truly=truly, later=(count > 0) & (torch.arange(FRAMES, device="cuda") > start), shared=facing[body][:, some].float().mean(-1), turned={}, alike={})
        for arm, notes in arms.items():
            maps = likeness_maps(notes, at[body, start, some], start)
            turned, best = searched(maps, points, anchor, shifts, camera)
            row["turned"][arm] = turned.cpu()
            row["alike"][arm] = dict(best=best.cpu(), **dict(zip(("truly", "still"), likeness(maps, points, torch.stack([truly, still]) @ anchor, shifts, camera).T.cpu())))
        made.append({k: v.cpu() if torch.is_tensor(v) else v for k, v in row.items()})
    return made


def table(rows):
    all_of = lambda pick: torch.cat([pick(row) for row in rows])
    truly, side = all_of(lambda r: r["truly"]), all_of(lambda r: r["side"])
    still = turning_error_between(torch.eye(3).expand_as(truly), truly).rad2deg()
    counted = all_of(lambda r: r["later"] & (r["shared"] > SHARED))
    for part, (low, high) in SIDES.items():
        kept = counted & (side >= low) & (side < high)
        turned = kept & (still > 30)
        for arm in rows[0]["turned"]:
            off = turning_error_between(all_of(lambda r: r["turned"][arm]), truly).rad2deg()
            right = all_of(lambda r: r["alike"][arm]["truly"] > r["alike"][arm]["still"])
            print(f"{part} {arm} pairs {kept.sum()} turning {off[kept].mean():.1f} still {still[kept].mean():.1f} median {off[kept].median():.1f} still {still[kept].median():.1f} true_beats_still {right[turned].float().mean():.3f} of {turned.sum()}")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("clips", nargs="+")
    args.add_argument("--sizes", nargs="+", type=int, default=[384, 768])
    args.add_argument("--out", type=Path, required=True)
    args = args.parse_args()
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    names = listed(args.clips)
    clips = [(name, to_gpu(truth), camera_path(numbers.cuda())) for name, (_, numbers, truth) in zip(names, ClipsInMetres(names, shaped=False))]
    spreads = [{arm: point_notes_spread_over_frames(notes, truth, camera) for arm, notes in arms_of(name, args.sizes).items()} for name, truth, camera in clips]
    rows = []
    for i, (name, truth, camera) in enumerate(clips):
        others = lambda arm, which: sum(s[arm][which] for j, s in enumerate(spreads) if j != i)
        arms = {arm: torch.einsum("cd,tdhw->tchw", evened(others(arm, 0) / others(arm, 1)), notes) for arm, notes in arms_of(name, args.sizes).items()}
        rows += searched_clip(name, arms, truth, camera)
        print(name, len(rows), flush=True)
    torch.save(rows, args.out)
    table(rows)
