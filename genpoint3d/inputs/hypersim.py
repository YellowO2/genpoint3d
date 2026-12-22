import argparse
import csv
import io
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import cv2
import h5py
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

AUTHORS = Path.home() / "src/ml-hypersim"
sys.path[:0] = [str(AUTHORS / "contrib/99991"), str(Path.home() / "src/MoGe")]
from download import URLS, WebFile
from moge.utils.data_augmentation import warp_perspective
import utils3d_moge as utils3d

OUT = Path.home() / "scratch/cache/hypersim384"
SIZE = 384
WALL, FLOOR, CEILING = 1, 2, 22
WIDEST = np.tan(np.pi / 6) * 768 / 1024
NARROWEST = 0.6
LEAST_SEEN, LEAST_PIXELS = 0.5, 100
MOST_OUTSIDE = 0.05
PIXEL_TO_UV = np.array([[2, 0, -1], [0, -2, 1], [0, 0, 1.0]])
UP_TO_DOWN = np.diag([1.0, -1.0, -1.0])


def table(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def camera_of(row):
    uv_to_ray = UP_TO_DOWN @ np.array([[float(row[f"M_cam_from_uv_{i}{j}"]) for j in range(3)] for i in range(3)])
    along = np.linspace(-1, 1, 41)
    border = np.array([corner for a in along for s in (-1, 1) for corner in ((a, s), (s, a))])

    def inside(share):
        uv = np.c_[border * WIDEST * share, np.ones(len(border))] @ np.linalg.inv(uv_to_ray).T
        return (uv[:, 2] > 0).all() and (np.abs(uv[:, :2] / uv[:, 2:]) <= 1 + 1e-6).all()

    share = max((s for s in np.linspace(NARROWEST, 1, 401) if inside(s)), default=None)
    if share is None:
        return None
    focal = 0.5 / (WIDEST * share)
    return uv_to_ray @ PIXEL_TO_UV, np.array([[focal, 0, 0.5], [0, focal, 0.5], [0, 0, 1]])


def warped_depth(depth, transform):
    known = np.isfinite(depth)
    flat = known & ~utils3d.np.depth_map_edge(depth, mask=known, kernel_size=5, ltol=0.01)
    nearest = warp_perspective(depth, transform, (SIZE, SIZE), "nearest")
    smooth = 1 / warp_perspective(1 / depth, transform, (SIZE, SIZE), "bilinear")
    return np.nan_to_num(np.where(warp_perspective(flat.astype(np.float32), transform, (SIZE, SIZE), "bilinear") == 1, smooth, nearest), nan=0.0)


def image_of(read, scene, camera, frame, metres, pixel_to_ray, lens, boxes, poses):
    pictures, geometry = [f"images/scene_{camera}_{kind}/frame.{frame:04d}" for kind in ("final_preview", "geometry_hdf5")]
    distance, instances, kinds = [read(f"{geometry}.{what}.hdf5") for what in ("depth_meters", "semantic_instance", "semantic")]
    picture = cv2.cvtColor(cv2.imdecode(np.frombuffer(read(f"{pictures}.tonemap.jpg"), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    height, width = distance.shape
    rays = np.stack([*np.meshgrid((np.arange(width) + 0.5) / width, (np.arange(height) + 0.5) / height), np.ones((height, width))], -1) @ pixel_to_ray.T
    transform = lens @ pixel_to_ray
    depth = warped_depth((distance * rays[..., 2] / np.linalg.norm(rays, axis=-1)).astype(np.float32), transform)
    instances, kinds = [warp_perspective(one.astype(np.int16), transform, (SIZE, SIZE), "nearest") for one in (instances, kinds)]
    rotation = UP_TO_DOWN @ poses["orientations"][frame].T
    eye = poses["positions"][frame] * metres
    K = lens * [[SIZE], [SIZE], [1]]
    pixels = np.stack([*np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5), np.ones((SIZE, SIZE))], -1)
    points = pixels @ np.linalg.inv(K).T * depth[..., None]
    labels = np.where(np.isin(kinds, (WALL, FLOOR, CEILING)), 0, -1)
    things = []
    for one in np.unique(instances[instances > 0]):
        mask = instances == one
        kind = np.bincount(np.maximum(kinds[mask], 0)).argmax()
        middle, size = rotation @ (boxes["positions"][one] * metres - eye), np.linalg.norm(boxes["extents"][one]) * metres
        far = np.linalg.norm(points[mask & (depth > 0)] - middle, axis=-1) / size
        trusted = kind not in (0, WALL, FLOOR, CEILING) and len(far) > 0 and np.isfinite(size) and (far > 0.505).mean() <= MOST_OUTSIDE
        if trusted:
            things.append((one, kind, middle, size))
        if kind not in (WALL, FLOOR, CEILING):
            labels[mask] = len(things) if trusted else -1
    if (depth > 0).mean() < LEAST_SEEN or ((labels > 0) & (depth > 0)).sum() < LEAST_PIXELS:
        return None
    ids, kind, middles, sizes = zip(*things)
    return dict(picture=warp_perspective(picture, transform, (SIZE, SIZE), "lanczos"), depth=depth.astype(np.float32), labels=labels.astype(np.int16),
                ids=np.array(ids, np.int16), kinds=np.array(kind, np.int16), middles=np.array(middles, np.float32), sizes=np.array(sizes, np.float32),
                K=K, extrinsics=np.block([[rotation, -(rotation @ eye)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))


def scene_made(url, frames, row, folder):
    scene = Path(url).stem
    camera = camera_of(row)
    if camera is None:
        return scene, 0, 0, "lens too tilted"
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=8, backoff_factor=1, status_forcelist=[429, 500, 502, 503])))
    archive = zipfile.ZipFile(WebFile(url, session))

    def read(name):
        content = archive.read(f"{scene}/{name}")
        return h5py.File(io.BytesIO(content))["dataset"][:] if name.endswith("hdf5") else content

    metres = float(row["settings_units_info_meters_scale"])
    boxes = {what: read(f"_detail/mesh/metadata_semantic_instance_bounding_box_object_aligned_2d_{what}.hdf5") for what in ("positions", "extents")}
    poses = {name: {what: read(f"_detail/{name}/camera_keyframe_{what}.hdf5") for what in ("positions", "orientations")} for name in {name for name, _ in frames}}
    made = 0
    for name, frame in frames:
        path = folder / f"{scene}.{name}.{frame:04d}.npz"
        if not path.exists():
            image = image_of(read, scene, name, frame, metres, *camera, boxes, poses[name])
            if image is None:
                continue
            with open(path.with_suffix(".part"), "wb") as file:
                np.savez(file, **image)
            os.replace(path.with_suffix(".part"), path)
        made += 1
    return scene, made, len(frames) - made, ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("train", "val"), required=True)
    p.add_argument("--images", type=int, required=True, help="spread evenly over the scenes")
    p.add_argument("--scenes", type=int, help="only this many scenes, spread over all of them")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    cv2.setNumThreads(1)
    frames = {}
    for row in table(AUTHORS / "evermotion_dataset/analysis/metadata_images_split_scene_v1.csv"):
        if row["split_partition_name"] == args.split:
            frames.setdefault(row["scene_name"], []).append((row["camera_name"], int(row["frame_id"])))
    each = -(-args.images // len(frames))
    chosen = {scene: [all_of[i] for i in np.unique(np.linspace(0, len(all_of) - 1, each).round().astype(int))] for scene, all_of in frames.items()}
    if args.scenes:
        chosen = {scene: chosen[scene] for scene in sorted(chosen)[:: len(chosen) // args.scenes][: args.scenes]}
    cameras = {row["scene_name"]: row for row in table(AUTHORS / "contrib/mikeroberts3000/metadata_camera_parameters.csv")}
    urls = {Path(url).stem: url for url in URLS}
    folder = OUT / args.split
    folder.mkdir(parents=True, exist_ok=True)
    total = 0
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(scene_made, urls[scene], those, cameras[scene], folder) for scene, those in chosen.items()]
        for done, job in enumerate(as_completed(jobs), 1):
            scene, made, left_out, why = job.result()
            total += made
            print(f"{done}/{len(jobs)} {scene}: {made} made, {left_out} left out {why}; {total} images", flush=True)


if __name__ == "__main__":
    main()
