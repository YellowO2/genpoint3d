# the race's one ruler: every version answers with the same things (a depth map and whose surface each pixel is, a mesh for each object, where each object and the camera are in every frame), scored on the same clips in the camera's frame
import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from genpoint3d.evaluate.shape.score import score, surface
from genpoint3d.model.fourd.data import COLOURED, MOVI, held_out

FITS = 40


def surface_of(field, corner, side):
    if (field > 0).sum() == 0:
        return None
    vertices, faces, _, _ = marching_cubes(np.pad(field, 1, constant_values=min(field.min(), -1e-3)), 0)
    return ((vertices - 0.5) / len(field) * side + corner).astype(np.float32), faces


def saved_scenes(args, model, clips_of, scene):
    from genpoint3d.model.fourd.objects import VAL, stacked
    model.load_state_dict(torch.load(args.out / "objects.pt")); model.eval()
    args.scenes.mkdir(parents=True, exist_ok=True)
    names = args.clips or VAL
    for name in names:
        tokens, truth = stacked([clips_of([name])[0]])
        with torch.no_grad():
            made = scene(model, model(*[t.cuda() for t in tokens])[0], {k: v.cuda() for k, v in truth[0].items()})
        with open(args.scenes / f"{name}.pkl", "wb") as f:
            pickle.dump({k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in made.items()}, f)
        print(name, flush=True)


def lined_up(made, true):
    rng = np.random.default_rng(0)
    a, b = made[rng.permutation(len(made))[:3000]], true[rng.permutation(len(true))[:3000]]
    tree, moved, scale, turn, shift = cKDTree(b), a.copy(), 1.0, np.eye(3), np.zeros(3)
    for _ in range(FITS):
        there, back = tree.query(moved)[1], cKDTree(moved).query(b)[1]
        p, q = np.concatenate([a, a[back]]), np.concatenate([b[there], b])
        pm, qm = p.mean(0), q.mean(0)
        U, S, V = np.linalg.svd((q - qm).T @ (p - pm)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ V))])
        turn = U @ D @ V; scale = (S * np.diag(D)).sum() / ((p - pm) ** 2).sum(); shift = qm - scale * turn @ pm
        moved = scale * a @ turn.T + shift
    return scale * made @ turn.T + shift


def shape_of(job):
    from genpoint3d.model.fourd.shapes import MIN_SEEN, Clip, seen_points
    name, body, t, vertices, faces = job
    clip = Clip(name, None)
    seen = seen_points(clip, body, range(len(clip.labels)), inner=True)
    if len(seen) < MIN_SEEN:
        return None
    mesh = np.load(COLOURED / f"{clip.assets[body]}.npz")
    size = float(mesh["diameter"]) * clip.scales[body]
    true = surface(mesh["vertices"] * clip.scales[body] @ clip.turns[body].T, mesh["faces"])
    in_object = np.linalg.inv(clip.in_cam[body, t])
    made = surface(vertices @ in_object[:3, :3].T + in_object[:3, 3], faces)
    rows = [score(points, true, seen, size) for points in (made, lined_up(made, true))]
    return [x for r in rows for x in (r.unseen_chamfer_share, r.unseen_covered, r.chamfer_share)]


def clip_scores(name, made):
    from genpoint3d.model.fourd.drawn import degrees, depth_scores
    from genpoint3d.model.fourd.objects import FRAMES, Clips
    truth = Clips([name])[0][1]
    frames, bodies, labels = torch.arange(FRAMES), truth["bodies"].numpy(), truth["labels"].numpy()
    depth = torch.from_numpy(made["depth"]); true_depth = truth["depth"]
    good = (true_depth > 0) & depth.isfinite()
    unit = float((true_depth[good] / depth[good]).median())
    scores = {k: float(v) for k, v in depth_scores(depth.flatten(1), truth, frames).items()}
    overlap = np.array([[((labels == b + 1) & (made["owner"] == q)).sum() / max(1, ((labels == b + 1) | (made["owner"] == q)).sum()) for q in range(len(made["to_camera"]))] for b in bodies]).reshape(len(bodies), -1)
    pairs = dict(zip(*linear_sum_assignment(-overlap)))
    rows, jobs = [], {way: [] for way in made["meshes"]}
    for k, b in enumerate(bodies):
        q = pairs.get(k); q = q if q is not None and overlap[k, q] > 0 else None
        cells = (labels == b + 1).sum((1, 2)); shown = cells >= 8
        row = dict(outline=overlap[k, q] if q is not None else 0.0, found=q is not None)
        since = np.repeat(np.eye(4)[None], FRAMES, 0)
        if q is not None:
            since = np.linalg.inv(made["camera"]) @ made["to_camera"][q] @ np.linalg.inv(made["to_camera"][q][0])
        points, rotation = truth["points"][k].numpy(), truth["rotations"][k].numpy()
        true = np.einsum("tij,nj->tni", rotation, points) + truth["shifts"][k].numpy()[:, None]
        got = np.einsum("tij,nj->tni", since[:, :3, :3], points) + since[:, None, :3, 3] * unit
        off = np.linalg.norm(got - true, axis=-1).mean(1) / float(truth["size"][k])
        if shown.any(): row["move seen"] = off[shown].mean()
        if (~shown).any(): row["move hidden"] = off[~shown].mean()
        turned, real = degrees(torch.from_numpy(since[:, :3, :3]).float(), truth["rotations"][k]).numpy(), degrees(torch.eye(3).expand(FRAMES, 3, 3), truth["rotations"][k]).numpy()
        large = shown & shown[0] & (real > 30)
        if large.any(): row["turn over 30"], row["never turning"] = turned[large].mean(), real[large].mean()
        rows.append(row)
        t = int(cells.argmax())
        for way, meshes in made["meshes"].items():
            mesh = meshes[q] if q is not None else None
            if mesh is not None:
                place = made["to_camera"][q][t]
                jobs[way].append((name, int(b), t, (mesh[0] @ place[:3, :3].T + place[:3, 3]) * unit, mesh[1]))
    return scores, rows, jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenes", type=Path, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    answers = {folder.name: {f.stem: clip_scores(f.stem, pickle.loads(f.read_bytes())) for f in sorted(folder.glob("*.pkl"))} for folder in args.scenes}
    shapes = {}
    with ProcessPoolExecutor(args.workers, get_context("spawn")) as pool:
        for version, clips in answers.items():
            for way in next(iter(clips.values()))[2]:
                jobs = [job for clip in clips.values() for job in clip[2][way]]
                shapes[version, way] = {job[:2]: row for job, row in zip(jobs, pool.map(shape_of, jobs)) if row is not None}
    average = lambda values: float(np.nanmean(values)) if len(values) else float("nan")
    for version, clips in answers.items():
        rows = [row for clip in clips.values() for row in clip[1]]
        print(version, f"{len(clips)} clips, {len(rows)} objects")
        for k in next(iter(clips.values()))[0]:
            print(f"  {k}: {average([clip[0][k] for clip in clips.values()]):.2f}")
        for k in ["outline", "found", "move seen", "move hidden", "turn over 30", "never turning"]:
            print(f"  {k}: {average([row[k] for row in rows if k in row]):.3f}")
    shared = set.intersection(*[set(rows) for rows in shapes.values()])
    new = {key for key in shared if held_out(str(np.load(MOVI / f"{key[0]}.meshes.npz")["asset"][key[1]]))}
    print("unseen side, never-seen chamfer / covered / whole chamfer in object sizes, on the objects every version has")
    for ((version, way), rows), (kind, keys) in product(shapes.items(), {"known scans": shared - new, "new scans": new}.items()):
        z = np.array([rows[k] for k in keys], float)
        print(f"  {kind} ({len(keys)}), {version} ({way}): as placed in the camera's frame {average(z[:, 0]):.3f} / {average(z[:, 1]):.2f} / {average(z[:, 2]):.3f}, after lining it up {average(z[:, 3]):.3f} / {average(z[:, 4]):.2f} / {average(z[:, 5]):.3f}; has a shape for {len(rows)}")


if __name__ == "__main__":
    main()
