from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from genpoint3d.harness.clips import SPLITS
from genpoint3d.model import CACHES, RAW, SCRATCH

OBJECTS = SCRATCH / "movi_objects"
FIRST_TRAIN = 500
SAMPLED_TRAIN = 300


def where(name):
    found = [(cache, frames) for cache, frames in CACHES.items() if (cache / f"{name}.pt").exists()]
    return found[0] if len(found) == 1 else (None, None) if not found else ("both", None)


def cache_labels(cache, name):
    d = torch.load(cache / f"{name}.pt", weights_only=False, map_location="cpu")
    segment, centre = d.get("segment"), d.get("centre_metric")
    labelled = 0.0 if segment is None else float((segment >= 0).float().mean())
    on_object = 0.0 if segment is None else float((segment >= 1).float().mean())
    centred = 0.0 if centre is None else float(torch.isfinite(centre).all(-1).all(0).float().mean())
    return labelled, on_object, centred


def objects(name, T):
    f = OBJECTS / f"{name}.npz"
    if not f.exists():
        return "missing"
    o = np.load(f)
    if "asset" not in o:
        return "no asset"
    if o["positions"].shape[1] != T or o["quaternions"].shape[1] != T:
        return f"{o['positions'].shape[1]} frames"
    return "ok"


def raw_segment(name):
    d = np.load(RAW / name / f"{name}.npy", allow_pickle=True).item()
    return "segment" in d, len(d["intrinsics"])


def clip_row(name, deep):
    cache, frames = where(name)
    row = {"name": name, "cache": None if cache is None else str(cache) if cache != "both" else "both",
           "frames": frames is not None and (frames / f"{name}.npy").exists()}
    raw_has, T = raw_segment(name) if (RAW / name / f"{name}.npy").exists() else (False, 24)
    row["raw_segment"], row["objects"] = raw_has, objects(name, T)
    if deep and cache not in (None, "both"):
        row["labelled"], row["on_object"], row["centred"] = cache_labels(cache, name)
    return row


def report(label, rows):
    n = len(rows)
    count = lambda f: sum(1 for r in rows if f(r))
    print(f"{label}: {n} clips")
    print(f"  in exactly one cache {count(lambda r: r['cache'] not in (None, 'both'))}, in both {count(lambda r: r['cache'] == 'both')}, "
          f"in none {count(lambda r: r['cache'] is None)}, with frames {count(lambda r: r['frames'])}")
    print(f"  objects npz ok {count(lambda r: r['objects'] == 'ok')}, "
          f"other {sorted({r['objects'] for r in rows if r['objects'] != 'ok'})}; raw segment {count(lambda r: r['raw_segment'])}")
    deep = [r for r in rows if "labelled" in r]
    if deep:
        lab = np.array([r["labelled"] for r in deep])
        obj = np.array([r["on_object"] for r in deep])
        cen = np.array([r["centred"] for r in deep])
        print(f"  cache content of {len(deep)}: segment on every point {int((lab == 1).sum())}, on none {int((lab == 0).sum())}; "
              f"points on an object median {np.median(obj):.2f}; centre on object points matches {np.mean(np.abs(cen - obj) < 1e-6):.3f}")
    usable = count(lambda r: r["cache"] not in (None, "both") and r["frames"] and r["objects"] == "ok"
                   and r.get("labelled", 1.0) == 1.0)
    print(f"  usable for the motion loss (cache, frames, objects, segment where read): {usable}", flush=True)


def main():
    val = (SPLITS / "val.txt").read_text().split()
    train = (SPLITS / "train.txt").read_text().split()
    rest = np.random.default_rng(0).choice(train[FIRST_TRAIN:], SAMPLED_TRAIN, replace=False).tolist()
    jobs = [(n, True) for n in val + train[:FIRST_TRAIN] + rest] + [(n, False) for n in train[FIRST_TRAIN:] if n not in set(rest)]
    with ThreadPoolExecutor(16) as pool:
        rows = dict(zip([n for n, _ in jobs], pool.map(lambda j: clip_row(*j), jobs)))
    report("val", [rows[n] for n in val])
    report(f"train, first {FIRST_TRAIN} (the harness pool)", [rows[n] for n in train[:FIRST_TRAIN]])
    report(f"train, {SAMPLED_TRAIN} sampled from the rest", [rows[n] for n in rest])
    report("train, all (cache content only where read)", [rows[n] for n in train])


if __name__ == "__main__":
    main()
