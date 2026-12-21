# build's training objects: Objaverse-LVIS and GSO objects resting on a floor, seen through a short camera arc, depth and mask ray-cast straight from the mesh, with each object's true signed distance in the box build would set at first sight
import argparse
import gzip
import json
import time
import urllib.request
import zlib
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.ndimage import binary_dilation, binary_fill_holes

DATA = Path.home() / "data" / "objaverse"
CACHE = Path.home() / "scratch" / "cache"
GSO = CACHE / "gso_coloured"
OUT = CACHE / "build_objects"
FAILED = DATA / "failed.tsv"
HF = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"
RES, FRAMES, FOCAL, STRIDE = 384, 24, 420.0, 4
GRID, BOX_MARGIN, MIN_CELLS, TRUNCATION = 64, 2.0, 8, 8.0
FILL = 256
MAX_FACES = 2_000_000
FLOOR, DOME = 100.0, 60.0
CUT_OFF_SHARE = 0.3
UP = np.array([0.0, 0.0, 1.0])
Y_UP_TO_Z_UP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


def lvis(count):
    quality = {r["UID"]: r for r in json.load(open(DATA / "annotated_800k.json"))}
    listed = sorted({u for uids in json.load(gzip.open(DATA / "lvis-annotations.json.gz")).values() for u in uids})
    good = [u for u in listed if u in quality and quality[u]["score"] >= 1 and quality[u]["is_scene"] == "false"
            and quality[u]["is_multi_object"] == "false" and quality[u]["is_transparent"] == "false"]
    return [str(u) for u in np.random.default_rng(0).permutation(good)[:count]]


def glb_faces(path):
    with open(path, "rb") as f:
        f.seek(12)
        layout = json.loads(f.read(int.from_bytes(f.read(4), "little") + 4)[4:])
    uses = np.bincount([n["mesh"] for n in layout.get("nodes", []) if "mesh" in n], minlength=len(layout.get("meshes", [])))
    return sum(use * layout["accessors"][q.get("indices", q["attributes"]["POSITION"])]["count"] // 3
               for mesh, use in zip(layout.get("meshes", []), uses) for q in mesh["primitives"])


def objaverse_mesh(uid, paths):
    path = DATA / paths[uid]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_name(f".{path.name}")
        urllib.request.urlretrieve(HF + paths[uid], unfinished)
        unfinished.rename(path)
    faces = glb_faces(path)
    assert faces <= MAX_FACES, f"{faces} faces"
    parts = [g for g in trimesh.load(path, force="scene", skip_materials=True).dump() if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    assert parts, "no triangles"
    offsets = np.cumsum([0] + [len(p.vertices) for p in parts])[:-1]
    vertices = np.concatenate([p.vertices for p in parts])
    low, high = vertices.min(0), vertices.max(0)
    return (vertices - (low + high) / 2) / (high - low).max(), np.concatenate([p.faces + o for p, o in zip(parts, offsets)]), Y_UP_TO_Z_UP


def gso_mesh(asset):
    mesh = np.load(GSO / f"{asset}.npz")
    return mesh["vertices"].astype(np.float64), mesh["faces"], np.eye(3)


def look_at(eye, target):
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, UP)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(forward, right), forward])
    pose[:3, 3] = -pose[:3, :3] @ eye
    return pose


def staged(vertices, upright, rng):
    scale = rng.uniform(1.0, 3.0) / (vertices.max(0) - vertices.min(0)).max()
    yaw = rng.uniform(0, 2 * np.pi)
    rest = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]) @ upright
    world = scale * vertices @ rest.T
    place = np.array([0.0, 0.0, -world[:, 2].min()])
    world += place
    low, high = world.min(0), world.max(0)
    across = np.linalg.norm(high - low)
    target = (low + high) / 2 + rng.normal(0, 0.05, 3) * across
    spans = np.linspace(rng.uniform(0.12, 0.45), rng.uniform(0.12, 0.45), FRAMES)
    if rng.random() < CUT_OFF_SHARE:
        heading = rng.uniform(0, 2 * np.pi)
        target += rng.uniform(0.4, 0.6) / spans.mean() * across * np.array([np.cos(heading), np.sin(heading), 0])
    azimuth = rng.uniform(0, 2 * np.pi) + np.linspace(0, rng.choice([-1, 1]) * np.radians(rng.uniform(10, 90)), FRAMES)
    elevation = np.radians(np.linspace(rng.uniform(5, 50), rng.uniform(5, 50), FRAMES))
    distance = across * FOCAL / RES / spans
    eyes = target + distance[:, None] * np.stack([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)], 1)
    return scale, rest, place, world, np.stack([look_at(e, target) for e in eyes])


def rendered(world, faces, cameras):
    scene = o3d.t.geometry.RaycastingScene()
    body = scene.add_triangles(o3d.core.Tensor(world.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    floor = np.array([[-FLOOR, -FLOOR, 0], [FLOOR, -FLOOR, 0], [FLOOR, FLOOR, 0], [-FLOOR, FLOOR, 0]], np.float32)
    scene.add_triangles(o3d.core.Tensor(floor), o3d.core.Tensor(np.array([[0, 1, 2], [0, 2, 3]], np.uint32)))
    scene.add_triangles(o3d.t.geometry.TriangleMesh.create_sphere(DOME, 24).translate(o3d.core.Tensor(world.mean(0).astype(np.float32))))
    v, u = np.mgrid[:RES, :RES] + 0.5
    in_cam = np.stack([(u - RES / 2) / FOCAL, (v - RES / 2) / FOCAL, np.ones_like(u)], -1).reshape(-1, 3)
    depth, labels = np.zeros((FRAMES, RES * RES), np.float32), np.zeros((FRAMES, RES * RES), bool)
    for t, pose in enumerate(cameras):
        eye = -pose[:3, :3].T @ pose[:3, 3]
        rays = np.concatenate([np.broadcast_to(eye, in_cam.shape), in_cam @ pose[:3, :3]], 1)
        hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))
        depth[t] = hit["t_hit"].numpy()
        labels[t] = hit["geometry_ids"].numpy() == body
    assert np.isfinite(depth).all(), "a ray left the dome"
    return depth.reshape(FRAMES, RES, RES), labels.reshape(FRAMES, RES, RES)


def first_sight_box(labels, depth, in_cam, turn, size):
    shown = np.flatnonzero(labels[:, ::STRIDE, ::STRIDE].sum((1, 2)) >= MIN_CELLS)
    if not len(shown):
        return None
    t = int(shown[0])
    v, u = np.nonzero(labels[t])
    z = depth[t, v, u].astype(np.float64)
    seen = np.stack([(u + 0.5 - RES / 2) * z / FOCAL, (v + 0.5 - RES / 2) * z / FOCAL, z], 1)
    low, high = np.percentile(seen, 5, axis=0), np.percentile(seen, 95, axis=0)
    back = np.linalg.inv(in_cam[t])
    centre_body = back[:3, :3] @ ((low + high) / 2) + back[:3, 3]
    return {"center": centre_body @ turn / size, "rotation": turn.T @ back[:3, :3], "scale": size / (BOX_MARGIN * float((high - low).max()))}


def surface_points(vertices, faces, spacing, rng):
    corners = vertices[faces]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    owner = np.repeat(np.arange(len(faces)), np.ceil(4 * area / spacing ** 2).astype(int))
    r1, r2 = np.sqrt(rng.random(len(owner)))[:, None], rng.random(len(owner))[:, None]
    c = corners[owner]
    return np.concatenate([vertices, (1 - r1) * c[:, 0] + r1 * (1 - r2) * c[:, 1] + r1 * r2 * c[:, 2]])


def solid(vertices, faces, rng):
    low = vertices.min(0)
    cell = (vertices.max(0) - low).max() / (FILL - 4)
    origin = low - 2 * cell
    at = np.floor((surface_points(vertices, faces, cell / 2, rng) - origin) / cell).astype(int)
    walls = np.zeros((FILL,) * 3, bool)
    walls[tuple(at.T)] = True
    return binary_fill_holes(binary_dilation(walls, np.ones((3, 3, 3), bool))), origin, cell


def signed_distance(vertices, faces, box, rng):
    filled, origin, cell = solid(vertices, faces, rng)
    centres = (np.stack(np.meshgrid(*[np.arange(GRID)] * 3, indexing="ij"), -1).reshape(-1, 3) + 0.5) / GRID - 0.5
    local = (centres / box["scale"]) @ box["rotation"].T + box["center"]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    distance = scene.compute_distance(o3d.core.Tensor(local.astype(np.float32))).numpy() * box["scale"] * GRID
    at = np.floor((local - origin) / cell).astype(int)
    within = ((at >= 0) & (at < FILL)).all(1)
    inside = np.zeros(len(local), bool)
    inside[within] = filled[tuple(at[within].T)]
    return (np.where(inside, -distance, distance).clip(-TRUNCATION, TRUNCATION)).reshape((GRID,) * 3).astype(np.float16)


def written(path, write):
    unfinished = path.with_name(f".{path.name}")
    with open(unfinished, "wb") as f:
        write(f)
    unfinished.rename(path)


def made(job):
    name, asset, mesh = job
    start = time.time()
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    vertices, faces, upright = mesh()
    assert len(faces) <= MAX_FACES, f"{len(faces)} faces"
    scale, rest, place, world, cameras = staged(vertices, upright, rng)
    depth, labels = rendered(world, faces, cameras)
    turn = cameras[0, :3, :3] @ rest
    pose = np.eye(4)
    pose[:3, 3] = cameras[0, :3, :3] @ place + cameras[0, :3, 3]
    in_cam = cameras @ np.linalg.inv(cameras[0]) @ pose
    box = first_sight_box(labels, depth, in_cam, turn, scale)
    assert box is not None, "never seen in 8 cells"
    sdf = signed_distance(vertices, faces, box, rng)
    K = np.array([[FOCAL, 0, RES / 2], [0, FOCAL, RES / 2], [0, 0, 1]])
    written(OUT / f"{name}.npz", lambda f: np.savez_compressed(f, depth=depth.astype(np.float16), mask=labels, K=K, in_cam=in_cam, asset=asset, size=scale,
                                                               turn=turn, sdf=sdf, **box))
    return name, f"{len(faces)} faces, {labels.mean():.3f} of the image, {(sdf < 0).sum()} cells inside, {time.time() - start:.1f}s"


def tried(job):
    try:
        return True, *made(job)
    except Exception as error:
        return False, job[0], f"{type(error).__name__}: {error}".replace("\n", " ")[:300]


def make(count, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    paths = json.load(gzip.open(DATA / "object-paths.json.gz"))
    jobs = [(f"g{p.stem}", p.stem, partial(gso_mesh, p.stem)) for p in sorted(GSO.glob("*.npz"))]
    jobs += [(f"o{u}", u, partial(objaverse_mesh, u, paths)) for u in lvis(count)]
    failed = {line.split("\t")[0] for line in FAILED.read_text().splitlines()} if FAILED.exists() else set()
    todo = [j for j in jobs if not (OUT / f"{j[0]}.npz").exists() and j[0] not in failed]
    print(len(todo), "objects to make", flush=True)
    with get_context("spawn").Pool(workers, maxtasksperchild=20) as pool:
        for ok, name, said in pool.imap_unordered(tried, todo):
            print(name, said if ok else f"failed: {said}", flush=True)
            if not ok:
                with open(FAILED, "a") as f:
                    print(f"{name}\t{said}", file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, required=True, help="every GSO mesh, then the first this many Objaverse-LVIS objects in a fixed shuffled order; made ones are skipped")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    make(args.count, args.workers)
