"""Training clips straight from Google's MOVi-F train shards, cached at 384 px like kubric_frames384, run in the movi venv:
  python -m genpoint3d.inputs.movi --root ~/data/movi_f/512x512 --first 700 --count 200
Record i of the train split is our Kubric clip i: records 0-699, the val and test clips' twins, go to kubric_frames384 under the clip's own name.
With --motion, every clip of a split gives only its objects' motion, from any resolution (the 128x128 shards hold the same motion):
  python -m genpoint3d.inputs.movi --root ~/data/movi_f/128x128 --motion train
With --labels384, only each cached clip's object labels at 384 px (nearest, like .depth384.npy) are added.
With --fetch, each missing shard is downloaded from Google, cached and deleted, so thousands of clips fit on one disk:
  python -m genpoint3d.inputs.movi --root ~/data/movi_f/512x512 --first 1004 --count 3000 --fetch --workers 4"""

import argparse
import json
import multiprocessing
import os
import shutil
import urllib.request
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
import tensorflow_datasets as tfds  # noqa: E402

from genpoint3d.data.KubricSequenceDataset import _distance_to_depth  # noqa: E402
from genpoint3d.data.kubric_models import FLIP, poses, turns  # noqa: E402
from genpoint3d.inputs.surface import surface_points  # noqa: E402

RES = 384
STRIDE = 4
FIRST_TRAIN = 700
OUT = Path.home() / "scratch" / "cache" / "movi_f384"
KUBRIC_VAL = Path.home() / "scratch" / "cache" / "kubric_frames384"
MOTION = Path.home() / "scratch" / "cache" / "movi_motion"
GSO = Path.home() / "data" / "gso"
FPS = 12
SHARDS = "https://storage.googleapis.com/kubric-public/tfds/movi_f/{}/1.0.0/{}"
UNUSED = ["object_coordinates", "normal", "forward_flow", "backward_flow"]


def cell_depth(depth, res):
    H, W = depth.shape[1:3]
    j = np.arange(res // STRIDE)
    rows = ((2 * STRIDE * j + 1) * H) // (2 * res)
    cols = ((2 * STRIDE * j + 1) * W) // (2 * res)
    return depth[:, rows][:, :, cols].astype(np.float32)


def name(record, split="train"):
    if split == "validation":
        return f"v{record:06d}"
    return f"{record:06d}" if record < FIRST_TRAIN else f"f{record:06d}"


def cameras(cam, hw):
    H, W = hw
    T = len(cam["positions"])
    f = float(cam["focal_length"]) / float(cam["sensor_width"]) * W
    K = np.tile(np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float32), (T, 1, 1))
    to_world = turns(cam["quaternions"].astype(np.float64)) @ FLIP
    E = np.tile(np.eye(4), (T, 1, 1))
    E[:, :3, :3] = to_world.transpose(0, 2, 1) @ to_world[0]
    E[:, :3, 3] = np.einsum("tji,tj->ti", to_world, cam["positions"][0] - cam["positions"])
    return K, E.astype(np.float32)


def object_poses(turn, place):
    pose = np.zeros(turn.shape[:2] + (4, 4))
    pose[..., :3, :3] = turn @ turn[:, :1].transpose(0, 1, 3, 2)
    pose[..., :3, 3] = place
    pose[..., 3, 3] = 1
    return pose.astype(np.float32)


def surfaces(inst, turn, gso, record):
    return np.stack([surface_points(asset.decode(), float(scale), gso, record * 100 + k + 1)[0] @ turn[k, 0].T
                     for k, (asset, scale) in enumerate(zip(inst["asset_id"], inst["scale"]))]).astype(np.float32)


def written(path, write):
    unfinished = path.with_name(f".{path.name}")
    with open(unfinished, "wb") as f:
        write(f)
    unfinished.rename(path)


def nearest384(frames):
    return np.stack([cv2.resize(f, (RES, RES), interpolation=cv2.INTER_NEAREST) for f in frames])


def labels384(ex):
    return nearest384(ex["segmentations"][..., 0]).astype(np.uint8)


def save_labels384(ex, out, clip, gso, record):
    written(out / f"{clip}.labels384.npy", lambda f: np.save(f, labels384(ex)))


def save(ex, out, clip, gso, record):
    hw = ex["video"].shape[1:3]
    K, E = cameras(ex["camera"], hw)
    low, high = ex["metadata"]["depth_range"]
    distance = low + ex["depth"][..., 0].astype(np.float32) * (high - low) / 65535
    depth = _distance_to_depth(distance, K)
    inst, cam = ex["instances"], ex["camera"]
    turn, place = poses({"quaternions": inst["quaternions"], "positions": inst["positions"],
                         "camera_quaternions": cam["quaternions"], "camera_positions": cam["positions"]})
    arrays = {".npy": np.stack([cv2.resize(f, (RES, RES), interpolation=cv2.INTER_AREA) for f in ex["video"]]),
              ".depth384.npy": nearest384(depth).astype(np.float32),
              ".labels.npy": cell_depth(ex["segmentations"][..., 0], RES).astype(np.uint8),
              ".labels384.npy": labels384(ex),
              ".poses.npy": object_poses(turn, place),
              ".surface.npy": surfaces(inst, turn, gso, record)}
    for suffix, array in arrays.items():
        written(out / f"{clip}{suffix}", lambda f: np.save(f, array))
    written(out / f"{clip}.camera.npz", lambda f: np.savez(f, intrinsics=K, extrinsics=E, hw=np.array(hw), video=int(ex["metadata"]["video_name"])))
    written(out / f"{clip}.meshes.npz", lambda f: np.savez(f, asset=np.array([a.decode() for a in inst["asset_id"]]),
                                                            scale=inst["scale"].astype(np.float64), turn=turn[:, 0].astype(np.float64)))


def save_motion(ex, out, clip, gso, record):
    inst = ex["instances"]
    pose = np.zeros(inst["positions"].shape[:2] + (4, 4), np.float32)
    pose[..., :3, :3] = turns(inst["quaternions"].astype(np.float64))
    pose[..., :3, 3] = inst["positions"]
    pose[..., 3, 3] = 1
    assets = [a.decode() for a in inst["asset_id"]]
    surface = np.stack([surface_points(a, float(s), gso, record * 100 + k + 1)[0] for k, (a, s) in enumerate(zip(assets, inst["scale"]))]).astype(np.float32)
    written(out / f"{clip}.npz", lambda f: np.savez(f, poses=pose, surface=surface, fps=FPS, asset=np.array(assets), scale=inst["scale"],
                                                    is_dynamic=inst["is_dynamic"], mass=inst["mass"], friction=inst["friction"],
                                                    restitution=inst["restitution"], video=int(ex["metadata"]["video_name"])))


def shard_starts(root, split):
    lengths = np.array([int(n) for n in next(s for s in json.loads((root / "dataset_info.json").read_text())["splits"]
                                              if s["name"] == split)["shardLengths"]])
    return np.concatenate([[0], np.cumsum(lengths)])


def shard_file(root, split, shard):
    return root / f"movi_f-{split}.tfrecord-{shard:05d}-of-{len(shard_starts(root, split)) - 1:05d}"


def fetched(path):
    with urllib.request.urlopen(SHARDS.format(path.parent.name, path.name)) as source:
        written(path, lambda f: shutil.copyfileobj(source, f, 1 << 24))


def records(root, split, shards, unused):
    files = [str(shard_file(root, split, s)) for s in shards]
    features = tfds.builder_from_directory(str(root)).info.features
    decoders = {k: tfds.decode.SkipDecoding() for k in unused}
    return tfds.as_numpy(tf.data.TFRecordDataset(files).map(lambda x: features.deserialize_example(x, decoders=decoders)))


def made_shard(job):
    root, shard, first, count, out, gso, only_labels, fetch = job
    make, unused = (save_labels384, UNUSED + ["video", "depth"]) if only_labels else (save, UNUSED)
    path, starts = shard_file(root, "train", shard), shard_starts(root, "train")
    wanted = range(max(first, starts[shard]), min(first + count, starts[shard + 1]))
    if not only_labels and all((out / f"{name(r)}.meshes.npz").exists() for r in wanted):
        return shard, {r: int(np.load(out / f"{name(r)}.camera.npz")["video"]) for r in wanted}
    downloaded = fetch and not path.exists()
    if downloaded:
        fetched(path)
    made = {}
    for record, ex in enumerate(records(root, "train", [shard], unused), starts[shard]):
        if record in wanted:
            make(ex, out, name(record), gso, record)
            made[record] = int(ex["metadata"]["video_name"])
    if downloaded:
        path.unlink()
    return shard, made


def motion_shard(job):
    root, split, shard, out, gso = job
    starts = shard_starts(root, split)
    for record, ex in enumerate(records(root, split, [shard], UNUSED + ["video", "segmentations", "depth"]), starts[shard]):
        save_motion(ex, out, name(record, split), gso, record)
    return shard, starts[shard + 1] - starts[shard]


def motion(root, split, out, gso, workers):
    out.mkdir(parents=True, exist_ok=True)
    shards = range(len(shard_starts(root, split)) - 1)
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for done, (shard, count) in enumerate(pool.imap_unordered(motion_shard, [(root, split, s, out, gso) for s in shards]), 1):
            print(f"{split} shard {shard}: {count} clips ({done}/{len(shards)})", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--first", type=int, default=FIRST_TRAIN)
    p.add_argument("--count", type=int)
    p.add_argument("--out", type=Path)
    p.add_argument("--gso", type=Path, default=GSO)
    p.add_argument("--motion", choices=["train", "validation"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--labels384", action="store_true")
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    if args.motion:
        return motion(args.root, args.motion, args.out or MOTION, args.gso, args.workers)
    if args.count is None:
        p.error("--count is needed unless --motion")
    if args.first < FIRST_TRAIN < args.first + args.count:
        raise SystemExit(f"records below {FIRST_TRAIN} are the val and test clips' twins: make them apart from the train clips")
    args.out = args.out or (KUBRIC_VAL if args.first < FIRST_TRAIN else OUT)
    args.out.mkdir(parents=True, exist_ok=True)
    starts = shard_starts(args.root, "train")
    shards = range(np.searchsorted(starts, args.first, "right") - 1, np.searchsorted(starts, args.first + args.count, "left"))
    jobs = [(args.root, s, args.first, args.count, args.out, args.gso, args.labels384, args.fetch) for s in shards]
    videos = {}
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for done, (shard, made) in enumerate(pool.imap_unordered(made_shard, jobs), 1):
            for record, video in made.items():
                if video in videos:
                    raise SystemExit(f"video {video} is records {videos[video]} and {record}")
                videos[video] = record
            print(f"shard {shard}: {len(made)} clips ({done}/{len(shards)}, {len(videos)} clips)", flush=True)
    if len(videos) != args.count:
        raise SystemExit(f"{len(videos)} clips made of {args.count}")


if __name__ == "__main__":
    main()
