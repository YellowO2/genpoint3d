# box: training data, the MuJoCo clips (objects at their scans' real size) in the form of the MOVi cache
import argparse
from pathlib import Path

import cv2
import numpy as np
from trimesh.transformations import quaternion_from_matrix

from genpoint3d.data.KubricSequenceDataset import _distance_to_depth
from genpoint3d.data.kubric_models import FLIP
from genpoint3d.inputs.movi import GSO, RES, cameras, cell_depth, save, written
from genpoint3d.inputs.surface import longest_side

OUT = Path.home() / "scratch" / "cache" / "real_size_f384"


def quaternions(turn):
    return np.stack([quaternion_from_matrix(t) for t in turn.reshape(-1, 3, 3)]).reshape(turn.shape[:-2] + (4,))


def as_movi_record(folder, gso):
    scene, render = np.load(folder / "scene.npz"), np.load(folder / "render.npz")
    T = int(scene["rendered_frames"])
    video = np.stack([cv2.imread(str(folder / "frames" / f"{t:03d}.png"))[..., ::-1] for t in range(T)])
    poses, names = scene["poses"][:T].swapaxes(0, 1), [str(n) for n in scene["names"]]
    instances = dict(asset_id=[n.encode() for n in names], scale=np.array([longest_side(n, gso) for n in names]),
                     quaternions=quaternions(poses[..., :3, :3]), positions=poses[..., :3, 3])
    camera = dict(quaternions=quaternions(scene["rot"][:T].swapaxes(-1, -2) @ FLIP), positions=scene["eye"][:T],
                  focal_length=0.5 / np.tan(np.radians(float(scene["fov"])) / 2), sensor_width=1)
    return dict(video=video, depth=render["depth"][..., None], segmentations=np.where(render["seg"] > len(names), 0, render["seg"])[..., None],
                metadata=dict(depth_range=(0, 65535), video_name=int(scene["seed"])), instances=instances, camera=camera)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+", type=Path)
    p.add_argument("--gso", type=Path, default=GSO)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for folder in args.clips:
        ex = as_movi_record(folder, args.gso)
        depth = cell_depth(_distance_to_depth(ex["depth"][..., 0], cameras(ex["camera"], ex["video"].shape[1:3])[0]), RES)
        written(args.out / f"{folder.name}.depth.npy", lambda f: np.save(f, depth))
        save(ex, args.out, folder.name, args.gso, ex["metadata"]["video_name"])
        print(folder.name, len(ex["instances"]["scale"]), "objects", flush=True)


if __name__ == "__main__":
    main()
