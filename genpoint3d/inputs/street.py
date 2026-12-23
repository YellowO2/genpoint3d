# box: the street clips (RealDriveSim: frames, true depth, camera, objects, kinds) and what the original DINOv3 says about each object, saved once
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from pi4 import Pi4
from transformers import AutoModel

from genpoint3d.inputs.pi4_tokens import pi4_encoded
from genpoint3d.inputs.street_fetch import KIND, intrinsics_in, objects_in, poses_in
from genpoint3d.model.fourd.data import STREET, STREET_MANY, STREET_SMALL

RAW = Path.home() / "data/realdrivesim/clips"
SHRINK = 4
FARTHEST = 1000
MEAN, DEVIATION = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def files(kind, name):
    return sorted((RAW / kind / name / "CS_FRONT").iterdir())


def camera_to_world(name):
    return poses_in(json.loads(next((RAW / "scene_metadata" / name).glob("scene_*.json")).read_text()))


def intrinsics(name):
    return intrinsics_in(json.loads(next((RAW / "calibration" / name).glob("*.json")).read_text()))


def picture(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def objects(name, f):
    return objects_in(*[cv2.imread(str(files(k, name)[f]), cv2.IMREAD_UNCHANGED) for k in ("semantic_segmentation_2d", "instance_segmentation_2d")])


@torch.inference_mode()
def meanings(dino, pictures, labels, bodies):
    summed, counts = torch.zeros(len(bodies), dino.config.hidden_size, device="cuda"), torch.zeros(len(bodies), device="cuda")
    for shown, frame in zip(pictures, labels):
        image = torch.from_numpy(shown).cuda().permute(2, 0, 1)[None].float() / 255
        image = (image - image.new_tensor(MEAN)[:, None, None]) / image.new_tensor(DEVIATION)[:, None, None]
        rows, columns = image.shape[2] // 16, image.shape[3] // 16
        with torch.autocast("cuda", dtype=torch.bfloat16):
            patches = dino(image).last_hidden_state[0, -rows * columns:].float()
        places = torch.from_numpy(np.searchsorted(bodies, frame)).cuda()
        patch = torch.arange(rows * columns, device="cuda").reshape(rows, columns).repeat_interleave(16, 0).repeat_interleave(16, 1)
        share = torch.bincount((places * rows * columns + patch).flatten(), minlength=len(bodies) * rows * columns).reshape(len(bodies), -1).float()
        summed += share @ patches; counts += share.sum(1)
    return (summed / counts[:, None]).cpu().numpy()


@torch.inference_mode()
def saved_clip(pi4, dino, name):
    colours = np.stack([picture(p) for p in files("rgb", name)])
    height, width = colours.shape[1] // SHRINK, colours.shape[2] // SHRINK
    small = np.stack([cv2.resize(c, (width, height), interpolation=cv2.INTER_AREA) for c in colours])
    middle = np.s_[:, SHRINK // 2::SHRINK, SHRINK // 2::SHRINK]
    depth = np.stack([np.load(p)["data"] for p in files("depth", name)])[middle]
    full = np.stack([objects(name, f) for f in range(len(colours))])
    bodies, labels = np.unique(full, return_inverse=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        start = pi4_encoded(pi4, torch.from_numpy(small).cuda().permute(0, 3, 1, 2)[None].float() / 255)["pi4enc"]
    arrays = {"rgb": small, "depth": np.where(depth < FARTHEST, depth, 0).astype(np.float32), "labels": labels.reshape(full.shape)[middle].astype(np.int16), "start": start.half().cpu().numpy()}
    for kind, array in arrays.items():
        np.save(STREET / f"{name}.{kind}.npy", array)
    every = np.s_[:, ::SHRINK // 2, ::SHRINK // 2]
    sharp = np.stack([np.load(p)["data"] for p in files("depth", name)])[every]
    np.savez(STREET / f"{name}.sharp.npz", depth=np.where(sharp < FARTHEST, sharp, 0).astype(np.float32), labels=labels.reshape(full.shape)[every].astype(np.int16))
    np.savez(STREET / f"{name}.clip.npz", K=intrinsics(name), world_to_camera=np.linalg.inv(camera_to_world(name)), hw=colours.shape[1:3], kinds=bodies // KIND, meanings=meanings(dino, colours, full, bodies))
    print(name, len(bodies), "objects", flush=True)


def turned(q):
    w, x, y, z = np.array([q["qw"], q["qx"], q["qy"], q["qz"]]) / np.linalg.norm([q["qw"], q["qx"], q["qy"], q["qz"]])
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


# where every object's true box is in every frame, seen from the camera; nan where it has none
def saved_boxes(name):
    bodies = np.unique(np.concatenate([np.unique(objects(name, f)) for f in range(len(files("rgb", name)))]))
    assert (bodies // KIND == np.load(STREET / f"{name}.clip.npz")["kinds"]).all(), name
    place, boxes = {int(b): i for i, b in enumerate(bodies)}, files("bounding_box_3d", name)
    poses, sizes = np.full((len(bodies), len(boxes), 4, 4), np.nan), np.full((len(bodies), 3), np.nan)
    for f, path in enumerate(boxes):
        for one in json.loads(path.read_text())["annotations"]:
            i, box = place.get(one["class_id"] * KIND + one["instance_id"]), one["box"]
            if i is not None:
                at = box["pose"]["translation"]
                poses[i, f] = np.eye(4); poses[i, f, :3, :3] = turned(box["pose"]["rotation"]); poses[i, f, :3, 3] = at["x"], at["y"], at["z"]
                sizes[i] = box["width"], box["length"], box["height"]
    np.savez(STREET / f"{name}.boxes.npz", poses=poses, sizes=sizes)
    print(name, np.isfinite(sizes[:, 0]).sum(), "of", len(bodies), "objects have a box", flush=True)


# a clip from street_fetch: what the brain starts from and the truth of its map, no depth
@torch.inference_mode()
def small_clip(pi4, dino, path):
    saved = np.load(path)
    colours = np.stack([cv2.cvtColor(cv2.imdecode(saved[f"rgb{i}"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for i in range(len(saved["frames"]))])
    small = np.stack([cv2.resize(c, (c.shape[1] // 2, c.shape[0] // 2), interpolation=cv2.INTER_AREA) for c in colours])
    labels, kinds = saved["labels"], saved["kinds"]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        start = pi4_encoded(pi4, torch.from_numpy(small).cuda().permute(0, 3, 1, 2)[None].float() / 255)["pi4enc"]
    said = meanings(dino, colours, labels, np.arange(len(kinds)))
    making = STREET_MANY / f".{path.name}"
    np.savez(making, start=start.half().cpu().numpy(), labels=labels[:, 1::2, 1::2], kinds=kinds, meanings=said, K=saved["K"], hw=saved["hw"], world_to_camera=saved["world_to_camera"])
    making.rename(STREET_MANY / path.name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--small", action="store_true", help="prepare every clip street_fetch has brought so far")
    p.add_argument("--most", type=int, help="of those, only this many")
    p.add_argument("--boxes", action="store_true", help="save the true boxes of the clips that have them")
    p.add_argument("--clips", nargs="+", default=sorted(f.name for f in (RAW / "rgb").iterdir()))
    args = p.parse_args()
    STREET.mkdir(parents=True, exist_ok=True)
    if args.boxes:
        for name in args.clips:
            saved_boxes(name)
        return
    pi4 = Pi4.from_pretrained("yyfz233/Pi4").cuda()
    dino = AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m").cuda().eval()
    if args.small:
        STREET_MANY.mkdir(parents=True, exist_ok=True)
        waiting = [f for f in sorted(STREET_SMALL.glob("*.npz")) if not f.name.endswith(".making.npz") and not (STREET_MANY / f.name).exists()]
        waiting = waiting[::max(1, len(waiting) // args.most)][:args.most] if args.most else waiting
        began = time.time()
        for f in waiting:
            small_clip(pi4, dino, f)
        print(len(waiting), "clips prepared in", round(time.time() - began), "s", flush=True)
        return
    for name in args.clips:
        if not (STREET / f"{name}.clip.npz").exists():
            saved_clip(pi4, dino, name)
    if (STREET / "middle.npz").exists():
        return
    every = np.concatenate([np.load(f)["meanings"] for f in sorted(STREET.glob("*.clip.npz"))])
    np.savez(STREET / "middle.npz", mean=every.mean(0), spread=every.std(0).mean())


if __name__ == "__main__":
    main()
