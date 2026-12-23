# box: the street clips (RealDriveSim: frames, true depth, camera, objects, kinds) and what the original DINOv3 says about each object, saved once
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from pi4 import Pi4
from transformers import AutoModel

from genpoint3d.inputs.pi4_tokens import pi4_encoded
from genpoint3d.model.fourd.data import STREET

RAW = Path.home() / "data/realdrivesim/clips"
SHRINK = 4
FARTHEST = 1000
KIND = 2 ** 24
MEAN, DEVIATION = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def files(kind, name):
    return sorted((RAW / kind / name / "CS_FRONT").iterdir())


def camera_to_world(name):
    scene = json.loads(next((RAW / "scene_metadata" / name).glob("scene_*.json")).read_text())
    images = sorted((d["datum"]["image"] for d in scene["data"] if "image" in d["datum"]), key=lambda i: i["filename"])
    poses = np.tile(np.eye(4), (len(images), 1, 1))
    for pose, image in zip(poses, images):
        q, t = image["pose"]["rotation"], image["pose"]["translation"]
        w, x, y, z = np.array([q["qw"], q["qx"], q["qy"], q["qz"]]) / np.linalg.norm([q["qw"], q["qx"], q["qy"], q["qz"]])
        pose[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
        pose[:3, 3] = t["x"], t["y"], t["z"]
    return poses


def intrinsics(name):
    saved = json.loads(next((RAW / "calibration" / name).glob("*.json")).read_text())
    K = saved["intrinsics"][saved["names"].index("CS_FRONT")]
    return np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]])


def picture(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def objects(name, f):
    kind, which = [cv2.imread(str(files(k, name)[f]), cv2.IMREAD_UNCHANGED).astype(np.int64) for k in ("semantic_segmentation_2d", "instance_segmentation_2d")]
    return kind[..., 2] * KIND + which[..., 2] + 256 * which[..., 1] + 65536 * which[..., 0]


@torch.inference_mode()
def meanings(dino, name, labels, bodies):
    summed, counts = torch.zeros(len(bodies), dino.config.hidden_size, device="cuda"), torch.zeros(len(bodies), device="cuda")
    for path, frame in zip(files("rgb", name), labels):
        image = torch.from_numpy(picture(path)).cuda().permute(2, 0, 1)[None].float() / 255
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
    np.savez(STREET / f"{name}.clip.npz", K=intrinsics(name), world_to_camera=np.linalg.inv(camera_to_world(name)), hw=colours.shape[1:3], kinds=bodies // KIND, meanings=meanings(dino, name, full, bodies))
    print(name, len(bodies), "objects", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", nargs="+", default=sorted(f.name for f in (RAW / "rgb").iterdir()))
    args = p.parse_args()
    STREET.mkdir(parents=True, exist_ok=True)
    pi4 = Pi4.from_pretrained("yyfz233/Pi4").cuda()
    dino = AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m").cuda().eval()
    for name in args.clips:
        if not (STREET / f"{name}.clip.npz").exists():
            saved_clip(pi4, dino, name)
    if (STREET / "middle.npz").exists():
        return
    every = np.concatenate([np.load(f)["meanings"] for f in sorted(STREET.glob("*.clip.npz"))])
    np.savez(STREET / "middle.npz", mean=every.mean(0), spread=every.std(0).mean())


if __name__ == "__main__":
    main()
