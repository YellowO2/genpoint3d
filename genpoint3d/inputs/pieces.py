# Training stages 1 and 3: every connected piece of the made-up scenes as spots with their true distance to its surface
import argparse
import itertools
import multiprocessing
import time

import numpy as np
import open3d as o3d
import torch
import trimesh
from igl.copyleft.cgal import mesh_boolean
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from genpoint3d.inputs.blocks import HELD_OUT, MOVING, MOVING_HELD_OUT, OUT, TRAIN, bent, name_of, placed, straight_mesh
from genpoint3d.inputs.pi4_tokens import written

NEAR, ANYWHERE, SKIN, SPREAD, REACH = 360_000, 180_000, 9_000, 0.025, 0.9
CORNER, ALONG, HUGE, SCENES, SCENES_HELD_OUT = 24, 65, 1.4, 24, 8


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


def united(solids):
    points, faces = zip(*solids)
    starts = np.cumsum([0, *map(len, points[:-1])])
    joined, outside, birth = mesh_boolean(np.concatenate(points), np.concatenate([f + s for f, s in zip(faces, starts)]), np.zeros((0, 3)), np.zeros((0, 3), faces[0].dtype), "union")
    return joined, outside, np.repeat(np.arange(len(solids)), [len(f) for f in faces])[birth]


def joined_parts(own, faces, points, count):
    surface = connected_components(coo_matrix((np.ones(2 * len(faces)), (faces[:, :2].T.ravel(), faces[:, 1:].T.ravel())), (len(points),) * 2), directed=False)[1][faces[:, 0]]
    sharing = coo_matrix((np.ones(len(faces)), (own, count + surface)), (count + surface.max() + 1,) * 2)
    return np.unique(connected_components(sharing, directed=False)[1][:count], return_inverse=True)[1]


def one_surface_each(some, knobs, turns, shifts):
    solids = [(placed(points, turn, shift), faces) for (points, faces), turn, shift in zip(map(solid, knobs), turns, shifts)]
    points, faces, own = united(solids)
    found = joined_parts(own, faces, points, len(some))
    if not found.any():
        return [(some, points, faces)]
    return [(some[found == i], *united([s for s, f in zip(solids, found) if f == i])[:2]) for i in range(found.max() + 1)]


def pieces_of(scene, pool):
    knobs, group, seen, turns, shifts = (scene[k] for k in ("knobs", "group", "seen", "turns", "shifts"))
    eyes = -np.einsum("tji,tj->ti", scene["extrinsics"][:, :3, :3], scene["extrinsics"][:, :3, 3])
    still = turns.ndim == 3
    if still:
        turns, shifts = (np.repeat(x[:, None], len(eyes), 1) for x in (turns, shifts))
    huge = np.linalg.norm(knobs[:, :3] + 2 * knobs[:, 4:5], axis=-1) > HUGE * np.linalg.norm(shifts[:, 0] - eyes.mean(0), axis=-1)
    kept = np.flatnonzero((group > 0) & ~huge)
    together = kept[:, None] if still else [kept[group[kept] == g] for g in np.unique(group[kept])]
    found = pool.starmap(one_surface_each, [(some, knobs[some], turns[some, 0], shifts[some, 0]) for some in together], chunksize=1)
    pieces = []
    for some, points, faces in itertools.chain(*found):
        looked = seen[:, some].sum(1)
        if looked.any():
            frame, turn, shift = 0 if still else looked.argmax(), turns[some[0]], shifts[some[0]]
            there = lambda x, t: placed((x - shift[t]) @ turn[t], turn[frame], shift[frame])
            pieces.append((some, frame, turn[frame], there(points, 0), faces, np.stack([there(eyes[t], t) for t in np.flatnonzero(looked)])))
    return pieces, [int(group[one[0][0][0]]) for one in found if len(one) > 1]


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


def save(name, pool):
    scene = dict(np.load(OUT / f"{name}.scene.npz"))
    pieces, split = pieces_of(scene, pool)
    parts, frames, turns, points, faces, eyes = zip(*pieces)
    of = np.full(len(scene["knobs"]), -1)
    for piece, some in enumerate(parts):
        of[some] = piece
    rows, meshes = zip(*pool.starmap(sampled, zip(points, faces, eyes, range(len(parts))), chunksize=1))
    corners = dict(corners=np.concatenate([m.vertices for m in meshes]).astype(np.float32), faces=np.concatenate([m.faces for m in meshes]).astype(np.int32), corner_counts=[len(m.vertices) for m in meshes], face_counts=[len(m.faces) for m in meshes])
    of_piece = {k: np.stack([r.pop(k) for r in rows]) for k in list(rows[0])}
    written(OUT / f"{name}.pieces.npz", lambda f: np.savez(f, of=of, split=np.array(split, int), frame=frames, turn=np.stack(turns).astype(np.float32), **of_piece, **corners))
    return f"{name}: {len(parts)} pieces of {(of >= 0).sum()} shapes, open {np.flatnonzero(~of_piece['closed']).tolist()}, groups not joined {split}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=("still", "moving"), default="still")
    p.add_argument("--scenes", type=int, default=SCENES)
    p.add_argument("--workers", type=int, default=20)
    args = p.parse_args()
    train, held_out = (TRAIN, HELD_OUT) if args.which == "still" else (MOVING, MOVING_HELD_OUT)
    left = [s for s in [*train[:args.scenes], *held_out[:min(args.scenes, SCENES_HELD_OUT)]] if not (OUT / f"{name_of(s)}.pieces.npz").exists()]
    start = time.time()
    with multiprocessing.get_context("spawn").Pool(args.workers, torch.set_num_threads, (1,)) as pool:
        for done, seed in enumerate(left, 1):
            print(save(name_of(seed), pool), f"{done} of {len(left)} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
