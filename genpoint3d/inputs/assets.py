"""Step 1, generate data: the rooms and furniture clips are made in, their collision pieces and free floor."""

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path

import coacd
import numpy as np
from scipy.ndimage import binary_closing, distance_transform_edt

from genpoint3d.inputs.catalogue import FURNITURE, ROOMS

HERE = Path(__file__).parent
PROPS_FILE, ROOMS_DIR = HERE / "props.npz", HERE / "rooms"
BLEND_MESHES = HERE.parent.parent / "scripts" / "blend_meshes.py"
PREPARE_ROOM = HERE / "prepare_room.py"
CELL, BAND, SAMPLES_PER_M2, MOST_SAMPLES, FLOOR_PER_M2 = 0.05, (0.003, 1.9), 4000, 200000, 20000
PIECE_THRESHOLD = 0.03

def polyhaven(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "asset-fetch/1.0"})).read()


def download_prop(name, folder):
    files = json.loads(polyhaven(f"https://api.polyhaven.com/files/{name}"))
    blend = files["blend"]["1k"]["blend"]
    for rel, url in [(f"{name}_1k.blend", blend["url"]), *((k, v["url"]) for k, v in blend.get("include", {}).items())]:
        path = folder / name / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(polyhaven(url))
    info = json.loads(polyhaven(f"https://api.polyhaven.com/info/{name}"))
    (folder / name / "info.json").write_text(json.dumps(dict(name=info["name"], authors=info["authors"], licence="CC0 (Poly Haven)", dimensions_mm=info["dimensions"])))


def blend_meshes(blend, out, blender_python):
    subprocess.run([blender_python, str(BLEND_MESHES), str(blend), str(out)], check=True)
    return np.load(out)


def triangles(meshes, skip=()):
    return [(meshes[f"v{b}"].astype(np.float64), meshes[f"f{b}"]) for b, name in enumerate(meshes["names"]) if name not in skip]


def make_props(folder, blender_python):
    out = {}
    for name in FURNITURE:
        download_prop(name, folder)
        parts = triangles(blend_meshes(folder / name / f"{name}_1k.blend", folder / name / "mesh.npz", blender_python))
        offsets = np.cumsum([0] + [len(v) for v, _ in parts])
        vertices, faces = np.concatenate([v for v, _ in parts]), np.concatenate([f + o for (_, f), o in zip(parts, offsets)])
        pieces = [np.asarray(v) for v, _ in coacd.run_coacd(coacd.Mesh(vertices, faces), threshold=PIECE_THRESHOLD, preprocess_mode="auto", seed=0)]
        out[f"pieces_{name}"] = np.concatenate(pieces)
        out[f"piece_sizes_{name}"] = np.array([len(p) for p in pieces])
        out[f"points_{name}"] = vertices
        out[f"faces_{name}"] = faces
        authors = json.loads((folder / name / "info.json").read_text())["authors"]
        print(f"{name}: {len(vertices)} vertices, {len(pieces)} convex pieces, size {np.ptp(vertices, 0).round(3)} m, authors {list(authors)}", flush=True)
    np.savez_compressed(PROPS_FILE, names=np.array(list(FURNITURE)), **out)


def surface_points(tris, rng, per_m2=SAMPLES_PER_M2, most=MOST_SAMPLES):
    points = []
    for t in tris:
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        if area.sum() == 0:
            continue
        k = rng.choice(len(t), int(min(most, max(50, area.sum() * per_m2))), p=area / area.sum())
        a, c = rng.random((2, len(k), 1))
        flip = a + c > 1
        a, c = np.where(flip, 1 - a, a), np.where(flip, 1 - c, c)
        points.append(t[k, 0] + a * (t[k, 1] - t[k, 0]) + c * (t[k, 2] - t[k, 0]))
    return np.concatenate(points)


def free_map(meshes, floor_names, tops, floor_z, bounds):
    rng = np.random.default_rng(0)
    points = surface_points([v[f] for v, f in triangles(meshes, floor_names)], rng)
    floor = surface_points(tops, rng, FLOOR_PER_M2, np.inf)
    low = points[(points[:, 2] > floor_z + BAND[0]) & (points[:, 2] < floor_z + BAND[1])]
    origin = floor[:, :2].min(0) - CELL
    shape = np.ceil((floor[:, :2].max(0) + CELL - origin) / CELL).astype(int) + 1
    has_floor = np.zeros(shape, bool)
    ij = np.floor((floor[:, :2] - origin) / CELL).astype(int)
    has_floor[ij[:, 0], ij[:, 1]] = True
    occupied = ~binary_closing(has_floor)
    if bounds is not None:
        centres = origin + (np.indices(shape).transpose(1, 2, 0) + 0.5) * CELL
        occupied |= ~((centres >= bounds[0]) & (centres <= bounds[1])).all(-1)
    ij = np.floor((low[:, :2] - origin) / CELL).astype(int)
    inside = (ij >= 0).all(1) & (ij < shape).all(1)
    occupied[ij[inside, 0], ij[inside, 1]] = True
    occupied[0, :] = occupied[-1, :] = occupied[:, 0] = occupied[:, -1] = True
    return distance_transform_edt(~occupied) * CELL, origin


def floor_tops(meshes, floor_names):
    tops = []
    for b, n in enumerate(meshes["names"]):
        if n in floor_names:
            t = meshes[f"v{b}"].astype(np.float64)[meshes[f"f{b}"]]
            normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            tops.append(t[normal[:, 2] > 0.99 * np.linalg.norm(normal, axis=1)])
    return tops


def make_room(name, rooms, blender_python):
    room = ROOMS[name]
    if "source" in room:
        subprocess.run([blender_python, str(PREPARE_ROOM), str(rooms / room["source"]), str(rooms / room["blend"]), *(["--show-hidden"] if room["show_hidden"] else []),
                        "--keep-hidden", *room["keep_hidden"], "--drop-images", *room["drop_images"]], check=True)
    meshes = blend_meshes(rooms / room["blend"], rooms / f"{name}_mesh.npz", blender_python)
    tops = floor_tops(meshes, room["floor"])
    if not tops:
        raise SystemExit(f"{name}: none of the floor objects {room['floor']} found")
    z = np.concatenate([t[..., 2].ravel() for t in tops])
    if np.ptp(z) > 1e-3:
        raise SystemExit(f"{name}: the floor's top is not flat: z {z.min():.4f} to {z.max():.4f}")
    dist, origin = free_map(meshes, room["floor"], tops, float(z.mean()), room["bounds"])
    ROOMS_DIR.mkdir(exist_ok=True)
    np.savez_compressed(ROOMS_DIR / f"{name}_free.npz", dist=dist, cell=CELL, origin=origin, floor_z=float(z.mean()))
    print(f"{name}: floor at z {z.mean():.4f}, free map {dist.shape} cells of {CELL} m, largest free disc {dist.max():.2f} m, "
          f"{(dist >= 0.8).sum()} cells with 0.8 m free", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["props", "room"])
    p.add_argument("--room")
    p.add_argument("--props-dir", default=str(Path.home() / "data/props"))
    p.add_argument("--rooms-dir", default=str(Path.home() / "data/rooms"))
    p.add_argument("--blender-python", default=str(Path.home() / "venvs/kubric/bin/python"))
    args = p.parse_args()
    if args.what == "props":
        make_props(Path(args.props_dir), args.blender_python)
    else:
        make_room(args.room, Path(args.rooms_dir), args.blender_python)


if __name__ == "__main__":
    main()
