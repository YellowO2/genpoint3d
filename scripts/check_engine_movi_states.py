import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

FIELDS = ("positions", "quaternions", "velocities", "angular_velocities", "mass", "friction", "restitution", "scale", "is_dynamic")


def wanted(objects, clips):
    out = {}
    for c in clips:
        o = np.load(objects / f"{c}.npz")
        out.setdefault(int(o["video"]), []).append((c, o["positions"]))
    return out


def scan(job):
    shard, root, objects, clips, out = job
    features = tfds.builder_from_directory(str(root)).info.features
    want = wanted(objects, clips)
    found = []
    for record in tf.data.TFRecordDataset([str(shard)]):
        raw = record.numpy()
        name = int(tf.train.Example.FromString(raw).features.feature["metadata/video_name"].bytes_list.value[0])
        if name not in want:
            continue
        ex = tfds.as_numpy(features.deserialize_example(record))
        inst = ex["instances"]
        for clip, positions in want[name]:
            if inst["positions"].shape != positions.shape or not np.allclose(inst["positions"], positions):
                continue
            np.savez_compressed(out / f"{clip}.npz", **{k: inst[k] for k in FIELDS}, asset=np.array([a.decode() for a in inst["asset_id"]]), video=name)
            found.append(clip)
            print(f"{clip}: video {name} in {shard.name}", flush=True)
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--objects", required=True)
    p.add_argument("--clips", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    root, objects, out = Path(args.root).expanduser(), Path(args.objects).expanduser(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    clips = Path(args.clips).expanduser().read_text().split()
    shards = sorted(root.glob("movi_f-*.tfrecord-*"))
    with Pool(args.workers) as pool:
        found = sum(pool.map(scan, [(s, root, objects, clips, out) for s in shards], chunksize=1), [])
    missing = sorted(set(clips) - set(found))
    print(f"=== {len(set(found))} of {len(clips)} clips found; missing {missing} ===", flush=True)
    if missing:
        raise SystemExit("some clips were not found")


if __name__ == "__main__":
    main()
