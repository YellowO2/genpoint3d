# Photos of real scanned things (Kubric val), each thing written as one to four of the five kinds, fitted to its scan, for picture_lessons to read as it reads the made scenes: python -m genpoint3d.inputs.real_things photos <clips, with commas> <folder>, on the card, then picture_lessons shapes, then python -m genpoint3d.inputs.real_things solids <workers> <folder> <lessons.pt> [<folder> <lessons.pt> ...], on the processor, every thing's own solid as its photo shows it, then picture_lessons notes, then beside <lessons.pt>, which puts the solids beside the lesson; pieces <folder> <out> <how many unseen photos> <larger than, pixels> writes the scenes of placed scans in pieces (the floor photos: 100 0, one of each MOVi clip: 100 3600); frames <folder of walks> <out> writes frames 2 to 8 of each walk as photos of their own, b000012's third as b0000123; and python -m genpoint3d.inputs.real_things score <lessons.pt> <saves>, which reads a save on them
import json
import sys
import time
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import open3d
import torch
import trimesh
from PIL import Image
from scipy.ndimage import label
from scipy.spatial import ConvexHull, cKDTree
from skimage.segmentation import watershed

from genpoint3d.data import clips
from genpoint3d.data.kubric_models import FINE, FLIP, first_camera, poses, shape
from genpoint3d.inputs.blocks import mesh_of
from genpoint3d.inputs.movi_things import PART
from genpoint3d.inputs.picture_lessons import TOGETHER, pieces_of, shown_of
from genpoint3d.model.shape_slots import superfrustum, turn_from_6d
from genpoint3d.model.whole_picture import ROOM, off_the_things, scene_of as scene_said
from genpoint3d.model.simple_shapes import FORMS, SIDE, flat_rays, scene_drawn, ways_of

DATA, FITS, SOLIDS = Path.home() / "data", Path.home() / "data/gso_as_shapes.pt", Path.home() / "data/gso_solids"
SHOWN, MOST, STARTS, STEPS, CUT, CLOSE, ENOUGH, FLOOR, GRID, PHOTO, HUGE = (0, 23), 4, 40, 1000, .15, .05, .85, (60., 60., 1.), 64, 256, 3
HELD_OUT, PIECE, WAY_IN, ROOMY = 900_000, 100, .1, .05
BOX, ROD, BALL, CONE, DISC = range(len(FORMS))
CARD_OR_NOT = "cuda" if torch.cuda.is_available() else "cpu"


# box: A thing's scan in its own box, its longest side one: its corners, walls and middle
def scan_of(asset):
    corners, walls = shape(asset, DATA / "gso", 1., FINE)
    middle = (corners.max(0) + corners.min(0)) / 2
    return corners - middle, np.array(walls), middle


def ready_for_rays(corners, walls):
    scene = open3d.t.geometry.RaycastingScene()
    scene.add_triangles(open3d.core.Tensor(corners.astype(np.float32)), open3d.core.Tensor(walls.astype(np.uint32)))
    return scene


def away_from(corners, walls, spots):
    return ready_for_rays(corners, walls).compute_signed_distance(open3d.core.Tensor(spots.astype(np.float32)), nsamples=11).numpy()


def grid_of():
    return np.stack(np.meshgrid(*[np.linspace(-ROOM, ROOM, GRID)] * 3, indexing="ij"), -1).reshape(-1, 3)


def cells_of(spots):
    return tuple(((spots + ROOM) / (2 * ROOM) * (GRID - 1)).round().astype(int).clip(0, GRID - 1).T)


# box: A thing's solid: its scan, with the rooms no photo can look into filled, those with no way in or only ways narrower than a tenth of the thing
def solid_of(asset):
    corners, walls, middle = scan_of(asset)
    away = away_from(corners, walls, grid_of()).reshape(GRID, GRID, GRID)
    rooms = watershed(-away, label(away > WAY_IN / 2)[0], mask=away > 0)
    shut = (away > 0) & (rooms != rooms[0, 0, 0])
    if shut.sum() < ROOMY * (away < 0).sum():
        return corners, walls, walls, away, np.zeros_like(shut), middle
    sides = corners[walls]
    across = np.cross(sides[:, 1] - sides[:, 0], sides[:, 2] - sides[:, 0])
    across *= 2 * ROOM / (GRID - 1) / np.linalg.norm(across, axis=1, keepdims=True).clip(1e-12)
    in_open = [~shut[cells_of(spots)] & (away_from(corners, walls, spots) > 0) for spots in (sides.mean(1) + across, sides.mean(1) - across)]
    outer = walls[in_open[0] | in_open[1]]
    filled = np.where((away < 0) | shut, -1, 1).astype(np.float32) * np.abs(away_from(corners, outer, grid_of())).reshape(GRID, GRID, GRID)
    return corners, walls, outer, filled, shut, middle


def keep_solid(asset):
    corners, walls, outer, filled, _, middle = solid_of(asset)
    torch.save(dict(skin=torch.from_numpy(skin_of(corners, outer, 4096)).float(), field=torch.from_numpy(filled).half(), middle=middle, corners=corners, walls=walls), SOLIDS / f"{asset}.part")
    (SOLIDS / f"{asset}.part").rename(SOLIDS / f"{asset}.pt")


# box: A thing's solid, made once for every set, ready for rays
@cache
def kept_solid(asset):
    solid = torch.load(SOLIDS / f"{asset}.pt", weights_only=False)
    return solid["skin"], solid["field"], solid["middle"], ready_for_rays(solid["corners"], solid["walls"])


def skin_of(corners, walls, many):
    return trimesh.sample.sample_surface(trimesh.Trimesh(corners, walls, process=False), many, seed=0)[0]


# box: The five kinds as the made scenes have them: a sharp or soft-edged box, a round rod, a ball, a cone that may end flat, a disc
def shapes_of(free, kind):
    sides, soft, narrow = free[..., :3].exp().clamp(.01, 1.5), free[..., 3].sigmoid() / 4, free[..., 4].sigmoid() * .6
    across, zero, one = sides[..., :2].mean(-1), torch.zeros_like(soft), torch.ones_like(soft)
    whole = sides.mean(-1)
    dilate = soft * sides.amin(-1) / 2
    high = torch.where(kind == ROD, sides[..., 2].maximum(1.02 * across), torch.where(kind == DISC, sides[..., 2].minimum(across), sides[..., 2]))
    boxed = torch.cat([sides - 2 * dilate[..., None], torch.stack([zero, dilate, one, zero, zero], -1)], -1)
    ball = torch.stack([.006 * whole, .006 * whole, .006 * whole, one, .497 * whole, one, zero, zero], -1)
    turned = torch.stack([across, across, high, one, zero, torch.where(kind == CONE, narrow, one), zero, zero], -1)
    knobs = torch.where((kind == BOX)[..., None], boxed, torch.where((kind == BALL)[..., None], ball, turned))
    return knobs, turn_from_6d(free[..., 5:11]), free[..., 11:]


def joined(shapes, spots):
    knobs, turns, at = shapes
    return superfrustum(torch.einsum("bnpi,bnij->bnpj", spots[:, None] - at[:, :, None], turns), knobs[:, :, None]).amin(1)


# box: Where a fit starts: the skin cut in as many heaps as there are shapes, each shape as large as its heap and turned along it
def begun(skin, kind):
    middles = skin[torch.randperm(len(skin), device="cuda")[:len(kind)]]
    for _ in range(15):
        heap = torch.cdist(skin, middles).argmin(-1)
        middles = torch.stack([skin[heap == j].mean(0) if (heap == j).any() else middles[j] for j in range(len(kind))])
    made = []
    for j, one in enumerate(kind.tolist()):
        own = skin[heap == j] if (heap == j).sum() > 5 else skin
        axes = torch.linalg.svd(own - own.mean(0), full_matrices=False)[2]
        axes = axes[[1, 0, 2] if one == DISC else [2, 1, 0]]
        axes[2] = torch.linalg.cross(axes[0], axes[1])
        if one == CONE and torch.rand(1) < .5:
            axes[1:] = -axes[1:]
        along = own @ axes.T
        made.append(torch.cat([(along.amax(0) - along.amin(0)).clamp_min(.02).log(), torch.zeros(2, device="cuda"), axes[0], axes[1], (along.amax(0) + along.amin(0)) / 2 @ axes]))
    return torch.stack(made)


# box: A thing fitted by so many shapes, from many starts of random kinds, by what is inside and outside its scan
def fitted(skins, spots, away, many):
    kind = torch.randint(len(FORMS), (len(skins), STARTS, many), device="cuda")
    kind[:, :len(FORMS)] = torch.arange(len(FORMS), device="cuda")[:, None]
    free = torch.stack([begun(skin, one) for skin, kinds in zip(skins, kind) for one in kinds]).requires_grad_()
    kind, of = kind.flatten(0, 1), torch.arange(len(skins), device="cuda").repeat_interleave(STARTS)
    fast = torch.optim.Adam([free], .02)
    rate = torch.optim.lr_scheduler.LinearLR(fast, 1., .05, STEPS)
    missed = lambda some: (joined(shapes_of(free, kind), spots[of][:, some]).clamp(-CUT, CUT) - away[of][:, some].clamp(-CUT, CUT)).abs().mean(1)
    for _ in range(STEPS):
        fast.zero_grad()
        missed(torch.randint(spots.shape[1], (768,), device="cuda")).sum().backward()
        free.grad.nan_to_num_()
        fast.step(), rate.step()
    with torch.no_grad():
        best = missed(slice(None)).nan_to_num(9.).view(-1, STARTS).argmin(1) + STARTS * torch.arange(len(skins), device="cuda")
        return [x[best].cpu() for x in shapes_of(free, kind)]


# box: How much of the scan's skin the shapes come near, and how much of theirs is near the scan's
def close(shapes, skin):
    built = skin_of_all(shapes)[0]
    return min((cKDTree(one).query(other)[0] < CLOSE).mean() for one, other in ((built, skin), (skin, built)))


def skin_of_all(shapes, thick=4000):
    knobs, turns, at = shapes
    kept, area = [], [trimesh.Trimesh(*(mesh_of(own.double().numpy())[j] for j in (0, 3)), process=False).area for own in knobs]
    for i, own in enumerate(knobs):
        corners, _, _, walls = mesh_of(own.double().numpy())
        spots = torch.from_numpy(skin_of(corners, walls, max(50, int(thick * len(knobs) * area[i] / sum(area))))).float() @ turns[i].T + at[i]
        others = [j for j in range(len(knobs)) if j != i]
        if others:
            spots = spots[joined([x[None, others] for x in (knobs, turns, at)], spots[None])[0] > -1e-3 * longest(knobs).max()]
        kept.append(spots)
    return torch.cat(kept).numpy(), np.repeat(np.arange(len(kept)), [len(x) for x in kept])


# box: The fewest shapes that come near enough to the scan, or as many of the four as come nearest
def written_as_shapes(scans):
    skins = np.stack([skin_of(corners, walls, 4096) for corners, walls, _ in scans])
    rng = np.random.default_rng(0)
    spots = np.concatenate([skins[:, :2048], skins[:, :2048] + rng.normal(size=(len(scans), 2048, 3)) * .04, rng.random((len(scans), 2048, 3)) * 2 * ROOM - ROOM], 1)
    away = np.stack([away_from(corners, walls, some) for (corners, walls, _), some in zip(scans, spots)])
    on_card = [torch.from_numpy(x).float().cuda() for x in (skins, spots, away)]
    best, near = [None] * len(scans), np.zeros(len(scans))
    for many in range(1, MOST + 1):
        for some in np.array_split(np.flatnonzero(near < ENOUGH), max(1, (near < ENOUGH).sum() * many // 24)):
            for i, *shapes in zip(some, *fitted(*[x[some] for x in on_card], many)):
                if (now := close(shapes, skins[i])) > near[i]:
                    best[i], near[i] = shapes, now
        print(f"{many} shapes: {(near >= ENOUGH).sum()} of {len(scans)} things close enough, share close {near.mean():.3f}, worst {near.min():.2f}", flush=True)
    return best


def newly_fitted(assets):
    scans = [scan_of(asset) for asset in assets]
    return {asset: (*shapes, middle) for asset, shapes, (_, _, middle) in zip(assets, written_as_shapes(scans), scans)}


# box: Photos of placed scans in pieces, their things as boxes: those that show the most unseen things apart, a photo that shows no taught thing larger than asked left out
def pieces(folder, out, unseen, larger_than):
    folder, out, ranked = Path(folder), Path(out), []
    for file in sorted(folder.glob("*.scene.npz")):
        name, scene = file.name.removesuffix(".scene.npz"), dict(np.load(file))
        scene.setdefault("part", np.full(len(scene["assets"]), "unseen" if int(name[1:]) >= HELD_OUT else "taught"))
        scene |= {k: scene[k].reshape(len(scene["knobs"]), -1, *size)[:, 0] for k, size in (("turns", (3, 3)), ("shifts", (3,)))}
        scene |= dict(look=scene["group"], pairs=np.zeros((0, 2), int), stuck=np.zeros(0, bool))
        pixels = scene["seen"][0, 1:]
        ranked.append((*(((pixels > least) & (scene["part"] == part)).sum() for part, least in (("unseen", int(larger_than)), ("unseen", 0), ("taught", int(larger_than)))), name, scene))
    apart = {name for *_, name, _ in sorted((one for one in ranked if one[1]), key=lambda one: (-one[0], -one[1], one[2], one[3]))[:int(unseen)]}
    kept = [("unseen", name, scene) for *_, name, scene in ranked if name in apart], [("taught", name, scene) for *_, taught, name, scene in ranked if taught and name not in apart]
    for some in filter(None, kept):
        for at, (part, name, scene) in enumerate(some):
            piece = out / part / f"{at // PIECE:02d}"
            piece.mkdir(parents=True, exist_ok=True)
            (piece / f"{name}.png").symlink_to(folder / f"{name}.png")
            np.savez(piece / f"{name}.scene.npz", **scene)
        shown = [(scene["part"][scene["seen"][0, 1:] > least] == some[0][0]).sum() for least in (int(larger_than), 0) for _, _, scene in some]
        print(f"{some[0][0]}: {len(some)} photos, {sum(shown[:len(some)])} such things over {larger_than} pixels, {sum(shown[len(some):])} seen at all", flush=True)


# box: Every later frame of a walk as a photo of its own, told from its own camera
def frames(walks, out):
    walks, out = Path(walks), Path(out)
    out.mkdir(parents=True)
    for file in sorted(walks.glob("*.scene.npz")):
        name, scene = file.name.removesuffix(".scene.npz"), dict(np.load(file))
        assert len(scene["labels"]) == TOGETHER
        for k, picture in list(enumerate(shown_of(walks, name)))[1:]:
            turn, shift = scene["extrinsics"][k, :3, :3], scene["extrinsics"][k, :3, 3]
            own = dict(turns=turn @ scene["turns"][:, k], shifts=scene["shifts"][:, k] @ turn.T + shift, thing_turns=turn @ scene["thing_turns"], thing_shifts=scene["thing_shifts"] @ turn.T + shift, extrinsics=np.eye(4)[None])
            Image.fromarray(picture).save(out / f"{name}{k + 1}.png")
            np.savez(out / f"{name}{k + 1}.scene.npz", **scene | own | {kind: scene[kind][k:k + 1] for kind in ("intrinsics", "depths", "labels", "seen")})


# box: The clip's things at one frame, in that frame's camera, and which way is up and how high the camera is
def standing(told, t):
    then = {k: v[:, t:t + 1] if k in ("positions", "quaternions") else v[t:t + 1] for k, v in told.items() if k in ("positions", "quaternions", "camera_positions", "camera_quaternions")}
    (turns, shifts), (camera, at) = poses(then), first_camera(then)
    return turns[:, 0], shifts[:, 0], FLIP @ camera.T[:, 2], at[2]


# box: One photo as the made scenes are written down: the fitted shapes where the things stand, the floor as a disc, and which shape each patch looks at
def scene_of(told, t, lens, fits):
    turns, shifts, up, high = standing(told, t)
    aside = np.linalg.svd(up[None])[2][1]
    floor = (np.array([*FLOOR, 1, 0, 1, 0, 0]), np.stack([aside, np.cross(up, aside), up], -1), -(high + FLOOR[2] / 2) * up, 0)
    seen_by = np.array([[384 * lens, 0, 192], [0, 384 * lens, 192], [0, 0, 1]])
    things = dict(assets=told["asset"], thing_turns=turns, thing_shifts=shifts, thing_sizes=told["scale"], part=np.full(len(shifts), "taught"))
    return things | as_shapes([floor], things, lens, fits) | dict(intrinsics=seen_by[None], extrinsics=np.eye(4)[None], hw=np.array([384, 384]))


# box: The things as their fitted shapes where they stand, and which of them each patch looks at
def as_shapes(rows, things, lens, fits):
    for thing, (asset, turn_of, shift, size) in enumerate(zip(things["assets"], things["thing_turns"], things["thing_shifts"], things["thing_sizes"])):
        *shapes, middle = fits[asset]
        for knobs, turn, at in zip(*(x.double().numpy() for x in shapes)):
            rows.append((np.where(np.isin(np.arange(8), (0, 1, 2, 4)), knobs * size, knobs), turn_of @ turn, turn_of @ (at + middle) * size + shift, thing + 1))
    knobs, turned, stands, thing = (np.stack(x) for x in zip(*rows))
    ways = ways_of(flat_rays("cpu").mean(1) / lens)
    _, far, _, first = scene_drawn([torch.from_numpy(x).float() for x in (knobs, turned, stands)], ways)
    deep = torch.where(first >= 0, far.gather(0, first.clamp_min(0)[None])[0] * ways[:, 2], 0)
    pairs = np.argwhere(np.triu(thing[:, None] == thing, 1))
    return dict(knobs=knobs, turns=turned, shifts=stands, group=thing, look=thing, pairs=pairs, stuck=np.ones(len(pairs), bool),
                depths=deep.view(1, SIDE, SIDE).numpy(), labels=(first + 1).view(1, SIDE, SIDE).numpy().astype(np.uint8))


def photos(names, folder):
    torch.manual_seed(0)
    began, folder, told = time.time(), Path(folder), {name: dict(np.load(DATA / "shape_data/movi_objects_val" / f"{name}.npz", allow_pickle=True)) for name in names.split(",")}
    folder.mkdir(parents=True)
    assets = sorted({str(asset) for one in told.values() for asset in one["asset"]})
    fits = torch.load(FITS, weights_only=False) if FITS.exists() else {}
    missing = [asset for asset in assets if asset not in fits]
    if missing:
        fits |= newly_fitted(missing)
        torch.save(fits, FITS)
    print(f"{len(assets)} things, {len(missing)} of them newly written as shapes {time.time() - began:.0f}s", flush=True)
    for name, one in told.items():
        clip, truth = clips.kubric(DATA / "kubric" / name)
        for t in SHOWN:
            Image.fromarray(clip.frames[t]).resize((384, 384), Image.LANCZOS).save(folder / f"k{name}{t:02d}.png")
            np.savez(folder / f"k{name}{t:02d}.scene.npz", **scene_of(one, t, truth.intrinsics[0, 0] / truth.size[1], fits))
    print(f"photos written {time.time() - began:.0f}s", flush=True)


# box: Every thing's own solid: how far each spot of its box is from its skin, its skin, and where it stands in the photo
def solids(workers, *places):
    SOLIDS.mkdir(exist_ok=True)
    pieces = pieces_of(places)
    wanted = {str(asset) for folder, names, _ in pieces for name in names for asset in np.load(folder / f"{name}.scene.npz")["assets"]}
    missing = sorted(asset for asset in wanted if not (SOLIDS / f"{asset}.pt").exists())
    with get_context("spawn").Pool(int(workers)) as pool:
        pool.map(keep_solid, missing, chunksize=1)
    print(f"{len(missing)} of {len(wanted)} scans made solid", flush=True)
    for folder, names, out in pieces:
        torch.save(solids_of(folder, names, torch.tensor([told["true_lens"] for _, told in torch.load(out.with_suffix(".shapes"), weights_only=False)])), out.with_suffix(".solids"))


# box: The solids beside the lesson, at the size Pi4 reads the photo at
def solids_beside(lessons):
    kept, unscaled, things = (torch.load(Path(lessons).with_suffix(kind), weights_only=False) for kind in (".pt", ".shapes", ".solids"))
    scales = torch.tensor([float(kept["half"][kept["picture"] == i][0] / one["half"][0]) for i, (one, _) in enumerate(unscaled)])
    own = scales[things["picture"]]
    torch.save(kept | dict(things=things | dict(stands=things["stands"] * own[:, None], sizes=things["sizes"] * own, far=things["far"] * scales[:, None], shown=things["shown"].short())), lessons)
    Path(lessons).with_suffix(".solids").unlink()


def solids_of(folder, names, lens):
    scenes = [np.load(folder / f"{name}.scene.npz") for name in names]
    assets = sorted({str(asset) for scene in scenes for asset in scene["assets"]})
    skins, fields, middles, meets = zip(*map(kept_solid, assets))
    rows = [(i, assets.index(asset), turn, turn @ middles[assets.index(asset)] * size + shift, size)
            for i, scene in enumerate(scenes) for asset, turn, shift, size in zip(scene["assets"], scene["thing_turns"], scene["thing_shifts"], scene["thing_sizes"])]
    things = dict(zip(("picture", "asset", "turns", "stands", "sizes"), (torch.from_numpy(np.stack(x)).float() for x in zip(*rows))))
    things |= dict(picture=things["picture"].long(), asset=things["asset"].long(), assets=assets, skins=torch.stack(skins), fields=torch.stack(fields))
    shown = []
    for i, scene in enumerate(scenes):
        own, ways = (things["picture"] == i).nonzero()[:, 0], rays_of(lens[i])
        turns, stands, sizes = (things[k][own] for k in ("turns", "stands", "sizes"))
        rays = torch.cat([(-stands[:, None] @ turns).expand(-1, len(ways), -1), ways @ turns], -1) / sizes[:, None, None]
        far, thing = torch.stack([torch.from_numpy(meets[one].cast_rays(open3d.core.Tensor(own_rays.contiguous().numpy()))["t_hit"].numpy()) for one, own_rays in zip(things["asset"][own], rays)]).min(0)
        far, thing, ways = far.numpy(), thing.numpy(), ways.numpy()
        up, high = scene["turns"][0][:, 2], FLOOR[2] / 2 - scene["shifts"][0] @ scene["turns"][0][:, 2] - FLOOR[2]
        floor = np.where(ways @ up < -1e-6, -high / np.minimum(ways @ up, -1e-6), np.inf)
        shown.append((torch.from_numpy(np.where(np.isfinite(far) & (far < floor), own[0].item() + thing, -1)), torch.from_numpy(np.minimum(far, floor)).float()))
    things["shown"], things["far"] = (torch.stack(x) for x in zip(*shown))
    things["pixels"] = torch.bincount(things["shown"].flatten() + 1, minlength=len(rows) + 1)[1:]
    things["taught"] = (things["pixels"] >= 20) & torch.from_numpy(np.concatenate([scene["part"] for scene in scenes]) == "taught")
    print(f"{len(rows)} things in {len(scenes)} photos, {len(assets)} different, {(things['pixels'] > 60).sum()} over 60 pixels of a photo {PHOTO} wide, {(things['pixels'] < 20).sum()} under 20", flush=True)
    return things


def rays_of(lens):
    across = ((torch.arange(PHOTO) + .5) / PHOTO - .5) / lens
    return torch.nn.functional.normalize(torch.stack([*torch.meshgrid(across, across, indexing="xy"), torch.ones(PHOTO, PHOTO)], -1).flatten(0, 1), dim=-1)


# box: The ruler: how much of the true skin is near ours and of ours near the true, 1 is all, by the share of the thing's longest side it may be off, and how much of the room inside either is inside both, as built and with every shape moved along its line of sight to the true distance
def score(lessons, *saves):
    kept = torch.load(lessons, weights_only=False, mmap=True)
    things, half = kept["things"], kept["half"][:, None]
    knobs = torch.where(torch.isin(torch.arange(8), torch.tensor([0, 1, 2, 4])), kept["knobs"] * half, kept["knobs"])
    builds = {"the lesson's own shapes, placed perfectly": (torch.arange(len(kept["names"])), kept["picture"], knobs, kept["turns"], kept["middle"] + half * kept["at"])}
    for save in saves:
        saved = torch.load(save, weights_only=False, mmap=True, map_location="cpu")
        said = next(one for group, one in saved.items() if group.startswith(("TAUGHT", "UNSEEN")) and {one["names"][i] for i in one["pictures"].tolist()} & set(kept["names"]))
        scene = scene_said(*(said[k].cpu().float() for k in ("raws", "sures", "place", "exists")))
        row = torch.tensor([kept["names"].index(name) if name in kept["names"] else -1 for name in (said["names"][i] for i in said["pictures"].tolist())])
        builds[Path(save).parent.name + " " + Path(save).stem] = (row[row >= 0],) + tuple(x[scene.there] for x in (row.repeat_interleave(len(scene.there) // len(row)), scene.knobs, scene.turns, scene.middles))
    over = things["pixels"] > 60
    large, cut_off, hollow = things["pixels"] > PHOTO ** 2 / 10, outside_the_photo(things, kept["true_lens"].view(-1)) > .1, solid_share(things)[things["asset"]] < .5
    groups = {"over 60 pixels": over, "20 to 60": (things["pixels"] >= 20) & (things["pixels"] <= 60), "all from 20": things["pixels"] >= 20}
    groups |= {f"over 60 pixels, {name}": over & some for name, some in (("over a tenth of the photo", large), ("under a tenth", ~large), ("over a tenth of its skin outside the photo", cut_off), ("inside the photo", ~cut_off), ("hollow, under half of its hull solid", hollow), ("solid", ~hollow))}
    sorts = json.loads((DATA / "kubric_assets/GSO.json").read_text())["assets"]
    sort = [sorts[things["assets"][asset]]["metadata"]["category"] for asset in things["asset"].tolist()]
    part = [PART.get(things["assets"][asset], "kubric_val") for asset in things["asset"].tolist()]
    groups |= {f"over 60 pixels, {name}": over & torch.tensor([one == name for one in told]) for told in (part, sort) for name in sorted(set(told))}
    for title, (photos, picture, *shapes) in builds.items():
        read = [measured(things, i, [x[picture == i] for x in shapes], kept["true_lens"].view(-1)[i]) for i in photos.sort().values.tolist()]
        among = torch.isin(things["picture"], photos)
        table, huge, overlaps = np.concatenate([x[0] for x in read]), [x[1] for x in read], np.nanmean([x[2] for x in read])
        for name, some in groups.items():
            some = some[among]
            if not some.any():
                continue
            told = np.nanmean(table[some.numpy()], 0)
            print(f"{title} | {name} ({some.sum()}) | " + " | ".join(f"{how}: true skin near ours {x[0]:.2f} within 10%, {x[1]:.2f} within 5%, ours near the true {x[2]:.2f}, {x[3]:.2f}" for how, x in (("as built", told[:4]), ("at true distance", told[4:8]))) + f" | shared volume {told[9]:.2f} | shapes a thing {told[8]:.1f}, none near {(table[some.numpy(), 8] == 0).sum()}")
        print(f"{title} | said as floor or larger than any thing, a photo {np.mean(huge):.1f} | of the room our shapes fill, filled twice or more {overlaps:.2f}", flush=True)


def outside_the_photo(things, lens):
    skins = [things["skins"][asset] @ turn.T * size + stand for asset, turn, size, stand in zip(things["asset"], things["turns"], things["sizes"], things["stands"])]
    return torch.stack([((skin[:, 2:] <= 0) | ((skin[:, :2] / skin[:, 2:] * lens[i]).abs() > .5)).any(-1).float().mean() for skin, i in zip(skins, things["picture"])])


def solid_share(things):
    return torch.tensor([(field < 0).float().mean().item() * (2 * ROOM) ** 3 / ConvexHull(skin.numpy()).volume for field, skin in zip(things["fields"], things["skins"])])


def measured(things, i, shapes, lens):
    own = (things["picture"] == i).nonzero()[:, 0]
    skins = [(things["skins"][things["asset"][j]] @ things["turns"][j].T * things["sizes"][j] + things["stands"][j]).numpy() for j in own]
    trees, sizes, table = [cKDTree(skin) for skin in skins], things["sizes"][own].numpy(), np.full((len(own), 10), np.nan)
    huge = longest(shapes[0]) > HUGE * sizes.max()
    shapes, ways = [x[~huge] for x in shapes], rays_of(lens)[torch.arange(PHOTO ** 2).view(PHOTO, PHOTO)[::2, ::2].flatten()]
    table[:, [0, 1, 4, 5, 8, 9]] = 0
    if not len(shapes[0]):
        return table, huge.sum().item(), np.nan
    _, far, _, first = scene_drawn([x.to(CARD_OR_NOT) for x in shapes], ways.to(CARD_OR_NOT))
    first, true, seen = first.cpu(), things["far"][i].view(PHOTO, PHOTO)[::2, ::2].flatten(), things["shown"][i].view(PHOTO, PHOTO)[::2, ::2].flatten()
    grow = torch.ones(len(shapes[0]))
    for j in range(len(grow)):
        on = (first == j) & (seen >= 0)
        on = on & (seen == seen[on].mode().values) if on.any() else on
        if on.sum() >= 3:
            grow[j] = (true[on] / far[j].cpu()[on]).median()
    moved = [torch.where(torch.isin(torch.arange(8), torch.tensor([0, 1, 2, 4])), shapes[0] * grow[:, None], shapes[0]), shapes[1], shapes[2] * grow[:, None]]
    for at, build in ((0, shapes), (4, moved)):
        built, of = skin_of_all(build)
        off = np.stack([tree.query(built)[0] / size for tree, size in zip(trees, sizes)])
        nearest, off, ours = off.argmin(0), off.min(0), cKDTree(built)
        for j, (skin, size) in enumerate(zip(skins, sizes)):
            away = ours.query(skin)[0] / size
            table[j, at:at + 2] = [(away < within).mean() for within in (.1, .05)]
            if (nearest == j).any():
                table[j, at + 2:at + 4] = [(off[nearest == j] < within).mean() for within in (.1, .05)]
        if at == 0:
            belongs = [np.bincount(nearest[of == one]).argmax() for one in np.unique(of)]
            table[:, 8] = np.bincount(belongs, minlength=len(own))
            for j in set(belongs):
                its = [one for one, thing in zip(np.unique(of), belongs) if thing == j]
                table[j, 9] = shared_volume(things, own[j], [x[its] for x in build], np.concatenate([skins[j], built[np.isin(of, its)]]))
    corners = [things["stands"][j] + (torch.rand(8000, 3) - .5) * 2 * ROOM * things["sizes"][j] for j in own]
    spots = torch.cat(corners).to(CARD_OR_NOT)
    many = sum((superfrustum((spots - at) @ turn, one[None]) < 0).long() for one, turn, at in zip(*(x.to(CARD_OR_NOT) for x in shapes)))
    return table, huge.sum().item(), ((many > 1).sum() / (many > 0).sum()).item()


# box: The room that is inside both the true solid and our joined shapes, over the room inside either
def shared_volume(things, thing, shapes, skins):
    low, high = (torch.from_numpy(x).float() for x in (skins.min(0), skins.max(0)))
    spots = low + torch.rand(20000, 3) * (high - low)
    ours = superfrustum(torch.einsum("nsi,nij->nsj", spots - shapes[2][:, None], shapes[1]), shapes[0][:, None]).amin(0) < 0
    true = off_the_things(things, thing[None], spots[None])[0] < 0
    return ((ours & true).sum() / (ours | true).sum()).item()


def longest(knobs):
    return knobs[:, :3].amax(-1) + 2 * knobs[:, 4]


if __name__ == "__main__":
    dict(photos=photos, pieces=pieces, frames=frames, solids=solids, beside=solids_beside, score=score)[sys.argv[1]](*sys.argv[2:])
