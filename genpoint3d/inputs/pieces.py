# Training stages 1 and 3: every single shape of the made-up scenes as spots with their true distance to its surface
import argparse
import multiprocessing
import random
import time

import numpy as np
import open3d as o3d
import torch
import trimesh
from igl.copyleft.cgal import mesh_boolean

from genpoint3d.inputs.blocks import OUT, STILL, bent, placed, straight_mesh
from genpoint3d.inputs.pi4_tokens import written

NEAR, ANYWHERE, SKIN, SPREAD, REACH = 60_000, 30_000, 9_000, 0.025, 0.9
CORNER, ALONG, HUGE = 24, 65, 1.4


def closed(points, faces):
    mesh = trimesh.Trimesh(points, faces, process=False)
    mesh.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=6)
    a, b, c = mesh.faces.T
    mesh.update_faces((a != b) & (b != c) & (c != a))
    mesh.remove_unreferenced_vertices()
    return mesh


def no_gap(faces):
    there = np.sort(np.stack([faces, np.roll(faces, -1, 1)], -1).reshape(-1, 2) @ [1 << 32, 1])
    back = np.sort(np.stack([np.roll(faces, -1, 1), faces], -1).reshape(-1, 2) @ [1 << 32, 1])
    return (there == back).all()


def solid(knobs):
    points, _, _, faces = straight_mesh(knobs, CORNER, ALONG)
    if knobs[6]:
        points, faces = bent(torch.tensor(points), torch.tensor(knobs)).numpy(), faces[:, ::-1]
    size = np.ptp(points, 0).max()
    mesh = closed(points / size, faces)
    return mesh.vertices * size, mesh.faces


def whole(knobs):
    points, faces = solid(knobs)
    return mesh_boolean(points, faces, np.zeros((0, 3)), np.zeros((0, 3), faces.dtype), "union")[:2]


def pieces_of(scene):
    knobs, group, seen, turns, shifts = (scene[k] for k in ("knobs", "group", "seen", "turns", "shifts"))
    eyes = -np.einsum("tji,tj->ti", scene["extrinsics"][:, :3, :3], scene["extrinsics"][:, :3, 3])
    if turns.ndim == 3:
        turns, shifts = (np.repeat(x[:, None], len(eyes), 1) for x in (turns, shifts))
    huge = np.linalg.norm(knobs[:, :3] + 2 * knobs[:, 4:5], axis=-1) > HUGE * np.linalg.norm(shifts[:, 0] - eyes.mean(0), axis=-1)
    kept = np.flatnonzero((group > 0) & ~huge & seen.any(0))
    pieces = []
    for one, (points, faces) in zip(kept, map(whole, knobs[kept])):
        looked, turn, shift = seen[:, one] > 0, turns[one], shifts[one]
        frame = looked.argmax()
        pieces.append((frame, turn[frame], placed(points, turn[frame], shift[frame]), faces, np.stack([placed((eyes[t] - shift[t]) @ turn[t], turn[frame], shift[frame]) for t in np.flatnonzero(looked)])))
    return kept, pieces


def sampled(points, faces, eyes, seed):
    middle = (points.max(0) + points.min(0)) / 2
    size = np.linalg.norm(points - middle, axis=1).max() / REACH
    mesh, eyes, rng = closed((points - middle) / size, faces), (eyes - middle) / size, np.random.default_rng(seed)
    skin, face = trimesh.sample.sample_surface(mesh, NEAR, seed=rng)
    spots = np.concatenate([skin + rng.normal(size=skin.shape) * SPREAD, rng.uniform(-1, 1, (ANYWHERE, 3))]).astype(np.float16)
    asked, rays = o3d.core.Tensor(spots.astype(np.float32)), o3d.t.geometry.RaycastingScene(nthreads=1)
    rays.add_triangles(o3d.core.Tensor(mesh.vertices.astype(np.float32)), o3d.core.Tensor(mesh.faces.astype(np.uint32)))
    found = rays.compute_closest_points(asked, nthreads=1)
    nearest = found["points"].numpy()
    ways = mesh.face_normals[found["primitive_ids"].numpy()].astype(np.float32)
    faced = np.any([np.einsum("ni,ni->n", ways, eye.astype(np.float32) - nearest) > 0 for eye in eyes], 0)
    away = np.linalg.norm(nearest - spots, axis=1) * np.where(rays.compute_occupancy(asked, nthreads=1, nsamples=3).numpy() > 0, -1, 1)
    told = np.concatenate([spots, away[:, None].astype(np.float16)], 1)
    some = rng.permutation(NEAR)[:SKIN]
    return dict(near=told[:NEAR], anywhere=told[NEAR:], near_faced=faced[:NEAR], anywhere_faced=faced[NEAR:], skin=np.concatenate([skin[some], mesh.face_normals[face[some]]], 1).astype(np.float32),
                middle=middle.astype(np.float32), size=np.float32(size), closed=no_gap(mesh.faces)), mesh


def save(name):
    scene = dict(np.load(OUT / f"{name}.scene.npz"))
    kept, pieces = pieces_of(scene)
    frames, turns, points, faces, eyes = zip(*pieces)
    of = np.full(len(scene["knobs"]), -1)
    of[kept] = np.arange(len(kept))
    rows, meshes = zip(*map(sampled, points, faces, eyes, range(len(kept))))
    corners = dict(corners=np.concatenate([m.vertices for m in meshes]).astype(np.float32), faces=np.concatenate([m.faces for m in meshes]).astype(np.int32), corner_counts=[len(m.vertices) for m in meshes], face_counts=[len(m.faces) for m in meshes])
    of_piece = {k: np.stack([r.pop(k) for r in rows]) for k in list(rows[0])}
    assert of_piece["closed"].all(), f"open {np.flatnonzero(~of_piece['closed']).tolist()}"
    assert all(np.isfinite(of_piece[k]).all() for k in ("near", "anywhere", "skin", "middle", "size")), "not finite"
    written(OUT / f"{name}.pieces.npz", lambda f: np.savez(f, of=of, group=scene["group"][kept], frame=frames, turn=np.stack(turns).astype(np.float32), **of_piece, **corners))
    return f"{name}: {len(kept)} shapes"


def finished(name):
    return any((OUT / f"{name}.{end}.npz").exists() for end in ("pieces", "lists"))


def tried(name):
    try:
        return f"{name}: finished by another" if finished(name) else save(name)
    except Exception as wrong:
        return f"BAD {name}: {type(wrong).__name__} {wrong}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--called", default="b")
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args()
    names = [f.name.removesuffix(".scene.npz") for f in OUT.glob(f"{args.called}*.scene.npz")]
    left = sorted((n for n in names if not finished(n)), key=lambda n: (n.startswith(STILL), random.random()))
    print(len(names), "scenes,", len(left), "without distances", flush=True)
    start = time.time()
    with multiprocessing.get_context("spawn").Pool(args.workers, torch.set_num_threads, (1,)) as pool:
        for done, said in enumerate(pool.imap_unordered(tried, left), 1):
            print(said, f"{done} of {len(left)} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
