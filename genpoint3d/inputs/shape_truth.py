# Training data: each body's true shape as a few of MuJoCo's own shapes (SuperFit, CVPR 2026), and its clips drawn with them
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch as th
import trimesh
from geolipi.torch_compute import Sketcher, recursive_evaluate
from scipy.spatial import cKDTree
from superfit.algos.eval_tools import MeasurePack
from superfit.algos.prune import sampling_based_pruning
from superfit.algos.resfit import resfit
from superfit.symbolic.utils import gather_primitives
from superfit.utils import config
from superfit.utils.config import AlgorithmConfig, initialize_seeds
from superfit.utils.mesh_preprocess import cd_based_process_mesh_to_sdf
from superfit.utils.mesh_sdf import sdf_to_mesh
from superfit.utils.stats import Stats

from genpoint3d.inputs.surface import true_mesh
from viewer.save import save_meshes

KINDS = {"superfrustum": 0, "cuboid": 1}
GRID = 128
MARGIN = 0.9
SEEN = 20_000
FLOOR_THICK = 0.02
FLOOR_EDGE = 1.0
CACHE = Path.home() / "scratch/cache/movi_f384"
MOTION = Path.home() / "scratch/cache/movi_motion"
OUT = Path.home() / "data/shape_truth"
SHOW = Path.home() / "outputs/show"
GREY = 170
CLAIM_HOURS = 2
SLOT_SHAPES = 16


def settings(kind, rounds, alpha):
    config.main_setting()
    config.set_config_ablation(KINDS[kind], fastmode=True)
    AlgorithmConfig.DATA_RESOLUTION = GRID
    AlgorithmConfig.DECOMPOSE_RESOLUTION = GRID
    AlgorithmConfig.RESFIT_MAX_ITER = rounds
    AlgorithmConfig.SMOOTHEN = False
    AlgorithmConfig.TORCH_COMPILE = False
    if alpha is not None:
        AlgorithmConfig.LOSS_PRIMITIVE_COUNT_ALPHA = alpha
    initialize_seeds(seed=42)


def numbers(param):
    return np.array([float(v) for v in param], dtype=np.float64)


def rodrigues(axis_angle):
    angle = np.linalg.norm(axis_angle)
    x, y, z = axis_angle / max(angle, 1e-8)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def boxes(parts):
    centre, turn, half = [], [], []
    for part in parts:
        move = part.args[0]
        spin = move.args[0]
        centre.append(numbers(move.args[1]))
        turn.append(rodrigues(numbers(spin.args[1])).T)
        half.append(numbers(spin.args[0].args[0]) / 2)
    return np.array(centre), np.array(turn), np.array(half)


def box_sdf(points, centre, turn, half):
    local = np.abs((points - centre) @ turn) - half
    return np.linalg.norm(np.maximum(local, 0), axis=-1) + np.minimum(local.max(-1), 0)


def sdf_at(part, sketcher, points):
    return recursive_evaluate(part.tensor(), sketcher, coords=th.as_tensor(points, dtype=th.float32, device="cuda")).cpu().numpy()


def outside_surface(parts, sketcher):
    meshes = [sdf_to_mesh(recursive_evaluate(part.tensor(), sketcher), sketcher) for part in parts]
    area = np.array([mesh.area for mesh in meshes])
    points, labels = [], []
    for i, mesh in enumerate(meshes):
        on = trimesh.sample.sample_surface(mesh, max(int(SEEN * area[i] / area.sum()), 1), seed=i)[0]
        others = [sdf_at(part, sketcher, on) for j, part in enumerate(parts) if j != i]
        keep = np.min(others, 0) > 0 if others else np.ones(len(on), bool)
        points.append(on[keep])
        labels.append(np.full(keep.sum(), i))
    return meshes, np.concatenate(points), np.concatenate(labels)


def solid_body(asset, gso):
    body = true_mesh(asset, 1.0, str(gso))
    low, high = body.bounds
    centre, grow = (low + high) / 2, 2 * MARGIN / (high - low).max()
    source = OUT / "bodies" / f"{asset}.obj"
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        body.export(source)
    sketcher = Sketcher(resolution=GRID, n_dims=3)
    solid, target, _ = cd_based_process_mesh_to_sdf(str(source), sketcher)
    return body, centre, grow, sketcher, solid, target


def keep_solids(assets, gso):
    settings("cuboid", 1, None)
    for asset in assets:
        path = OUT / "solid" / f"{asset}.npz"
        if not path.exists():
            _, centre, grow, _, solid, _ = solid_body(asset, gso)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, vertices=(solid.vertices / grow + centre).astype(np.float32), faces=solid.faces.astype(np.int32))


def fit(asset, kind, rounds, alpha, gso):
    settings(kind, rounds, alpha)
    start = time.time()
    body, centre, grow, sketcher, solid, target = solid_body(asset, gso)
    Stats.reset()
    best, _ = resfit(solid)
    done = []
    while Stats.get(f"iter_{len(done)}.best_obj", root=True) is not None:
        done.append(Stats.get(f"iter_{len(done)}", root=True))
    pack = MeasurePack(measure=AlgorithmConfig.PRUNE_METRIC, target_mesh=solid, original_mesh=solid, target_sdf=target, len_weight=AlgorithmConfig.MPS_LEN_WEIGHT)
    program = sampling_based_pruning(best, sketcher, pack)[0]
    seconds = time.time() - start
    parts = gather_primitives(program)
    each = th.stack([recursive_evaluate(part.tensor(), sketcher) for part in parts]) < 0
    largest = each.flatten(1).sum(1).argsort(descending=True)[:SLOT_SHAPES]
    truth = target < 0
    iou, iou16 = (float((inside & truth).sum() / (inside | truth).sum()) for inside in (each.any(0), each[largest].any(0)))
    meshes, seen, label = outside_surface(parts, sketcher)
    to_body = lambda points: points / grow + centre
    near = trimesh.sample.sample_surface(body, SEEN, seed=0)[0]
    chamfer = (cKDTree(near).query(to_body(seen))[0].mean() + cKDTree(to_body(seen)).query(near)[0].mean()) / 2
    found = dict(asset=asset, kind=kind, rounds=rounds, alpha=AlgorithmConfig.LOSS_PRIMITIVE_COUNT_ALPHA, seconds=seconds, iou=iou, iou16=iou16, chamfer=chamfer, count=len(parts), program=str(program),
                 round_objective=[float(d["best_obj"]) for d in done], round_measure=[float(d["best_recon_measure"]) for d in done], round_seconds=[float(d["total_time"]) for d in done],
                 seen=to_body(seen).astype(np.float32), label=label.astype(np.int16),
                 vertices=np.concatenate([to_body(m.vertices) for m in meshes]).astype(np.float32),
                 faces=np.concatenate([m.faces for m in meshes]).astype(np.int32),
                 vertex_counts=[len(m.vertices) for m in meshes], face_counts=[len(m.faces) for m in meshes])
    if kind == "cuboid":
        middle, turn, half = boxes(parts)
        probe = np.random.default_rng(0).uniform(-1, 1, (4096, 3))
        exact = np.stack([box_sdf(probe, *box) for box in zip(middle, turn, half)])
        assert np.abs(exact - np.stack([sdf_at(part, sketcher, probe) for part in parts])).max() < 1e-4
        found.update(box_centre=to_body(middle), box_turn=turn, box_half=half / grow)
    return found


def claimed(claim):
    if claim.exists() and time.time() - claim.stat().st_mtime > CLAIM_HOURS * 3600:
        claim.unlink(missing_ok=True)
    try:
        os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def fits_name(kind, alpha):
    return kind if alpha is None else f"{kind}_alpha{alpha:g}"


def fit_all(assets, kind, rounds, alpha, gso):
    folder = OUT / fits_name(kind, alpha)
    folder.mkdir(parents=True, exist_ok=True)
    for asset in assets:
        path = folder / f"{asset}.npz"
        claim = folder / f"{asset}.claim"
        if path.exists() or not claimed(claim):
            continue
        found = fit(asset, kind, rounds, alpha, gso)
        np.savez(folder / f"{asset}.part.npz", **found)
        os.replace(folder / f"{asset}.part.npz", path)
        claim.unlink()
        print(f"{kind} {asset} alpha {found['alpha']:g} shapes {found['count']} iou {found['iou']:.3f} iou16 {found['iou16']:.3f} chamfer {100 * found['chamfer']:.2f}% of longest side {found['seconds']:.0f} s objective by round {np.round(found['round_objective'], 3).tolist()}", flush=True)


def clip_assets(clip):
    return list(np.load(CACHE / f"{clip}.meshes.npz")["asset"])


def body_colour(hue):
    return 255 * (0.55 + 0.4 * np.cos(2 * np.pi * (hue - np.arange(3) / 3)))


def floor_panel(clip, meshes, poses):
    motion = np.load(MOTION / f"{clip}.npz")
    world = motion["poses"][0, 0]
    turn = meshes["turn"][0] @ world[:3, :3].T
    shift = poses[0, 0, :3, 3] - turn @ world[:3, 3]
    spots = motion["poses"][:, :, :2, 3].reshape(-1, 2)
    low, high = spots.min(0) - FLOOR_EDGE, spots.max(0) + FLOOR_EDGE
    panel = trimesh.creation.box(extents=[*(high - low), FLOOR_THICK])
    panel.apply_translation([*(low + high) / 2, -FLOOR_THICK / 2])
    panel.vertices = panel.vertices @ turn.T + shift
    return panel


def fitted_pieces(found, scale):
    if found["kind"] == "cuboid":
        pieces = []
        for centre, turn, half in zip(found["box_centre"], found["box_turn"], found["box_half"]):
            place = np.eye(4)
            place[:3, :3], place[:3, 3] = turn, centre * scale
            pieces.append(trimesh.creation.box(extents=2 * half * scale, transform=place))
        return pieces
    corners = np.split(found["vertices"] * scale, np.cumsum(found["vertex_counts"])[:-1])
    walls = np.split(found["faces"], np.cumsum(found["face_counts"])[:-1])
    return [trimesh.Trimesh(c, w) for c, w in zip(corners, walls)]


def show(clip, kinds, alpha, gso):
    meshes, poses, camera = np.load(CACHE / f"{clip}.meshes.npz"), np.load(CACHE / f"{clip}.poses.npy"), np.load(CACHE / f"{clip}.camera.npz")
    pictures = np.load(CACHE / f"{clip}.npy")
    K = camera["intrinsics"][0].copy()
    K[:2] *= pictures.shape[1] / camera["hw"][0]
    cameras = np.linalg.inv(camera["extrinsics"])
    body_poses = poses.copy()
    body_poses[:, :, :3, :3] = poses[:, :, :3, :3] @ meshes["turn"][:, None]
    floor = floor_panel(clip, meshes, poses)
    still = np.tile(np.eye(4), (1, len(cameras), 1, 1))
    hues = np.arange(len(meshes["asset"])) / len(meshes["asset"])
    bodies = {"truth": []}
    for o, (a, s, h) in enumerate(zip(meshes["asset"], meshes["scale"], hues)):
        body = true_mesh(a, float(s), str(gso))
        bodies["truth"].append((o, body, np.tile(body_colour(h), (len(body.vertices), 1))))
    for kind in map(fits_name, kinds, [alpha] * len(kinds)):
        bodies[kind] = []
        for o, (a, s, h) in enumerate(zip(meshes["asset"], meshes["scale"], hues)):
            if (OUT / kind / f"{a}.npz").exists():
                pieces = fitted_pieces(np.load(OUT / kind / f"{a}.npz"), float(s))
                shades = [np.tile(body_colour(h) * (1 - 0.35 * (k % 2)), (len(p.vertices), 1)) for k, p in enumerate(pieces)]
                bodies[kind].append((o, trimesh.util.concatenate(pieces), np.concatenate(shades)))
        print(f"{clip} {kind} draws {len(bodies[kind])} of {len(hues)} bodies", flush=True)
    for name, drawn in bodies.items():
        save_meshes(SHOW / clip / f"{name}.npz", [floor] + [m for _, m, _ in drawn], [np.full((len(floor.vertices), 3), GREY)] + [c for _, _, c in drawn],
                    np.concatenate([still, body_poses[[o for o, _, _ in drawn]]]), cameras, K, pictures)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="*")
    p.add_argument("--kind", choices=list(KINDS), action="append", default=[])
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--gso", type=Path, default=Path.home() / "data/gso")
    p.add_argument("--assets", type=Path)
    p.add_argument("--alpha", type=float)
    p.add_argument("--solid", action="store_true")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()
    assets = args.assets.read_text().split() if args.assets else sorted({a for clip in args.clips for a in clip_assets(clip)})
    if args.solid:
        keep_solids(assets, args.gso)
    if args.show:
        for clip in args.clips:
            show(clip, args.kind, args.alpha, args.gso)
        return
    for kind in args.kind:
        fit_all(assets, kind, args.rounds, args.alpha, args.gso)


if __name__ == "__main__":
    main()
