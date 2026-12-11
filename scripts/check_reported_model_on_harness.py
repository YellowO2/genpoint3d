import argparse
import importlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import default_collate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from genpoint3d.harness.clips import STARTS, keep_start, split, start_of, stream
from genpoint3d.harness.score import gaps, paired, score, summary, table
from genpoint3d.model import same_depth, starts

SEED = 0


def old_code(root):
    for name in [m for m in sys.modules if m.split(".")[0] == "genpoint3d"]:
        del sys.modules[name]
    sys.path[0] = str(root)
    get = lambda module, name: getattr(importlib.import_module(f"genpoint3d.{module}"), name)
    old = SimpleNamespace(CachedClip=get("CachedClip", "CachedClip"), ClipDataset=get("train.data.ClipDataset", "ClipDataset"),
                          Run=get("train.score.Run", "Run"), Predictor=get("train.score.Predictor", "Predictor"),
                          black_out=get("train.tools.batch", "black_out"), visual_mask=get("train.tools.batch", "visual_mask"),
                          to_metres=get("train.tools.batch", "to_metres"), REACH=get("tools.traj_scale", "REACH"))
    if not Path(sys.modules["genpoint3d"].__file__).resolve().is_relative_to(Path(root).resolve()):
        raise SystemExit(f"genpoint3d came from {sys.modules['genpoint3d'].__file__}, not the old copy {root}")
    return old


def chunks(n, size):
    order = np.random.default_rng(SEED).permutation(n)
    k = -(-n // size)
    return [np.sort(order[i::k]) for i in range(k)]


@torch.no_grad()
def predict(old, run, device, clip, index, args):
    cached = old.CachedClip.from_dict(torch.load(args.cache / f"{clip.name}.pt", weights_only=False))
    T = cached.traj.shape[0]
    if T != clip.length or tuple(cached.hw) != clip.frames.shape[1:3]:
        raise ValueError(f"clip {clip.name}: cache {T} frames at {cached.hw}, harness {clip.length} at {clip.frames.shape[1:3]}")
    same_depth(clip, args.frames)
    uv, t = torch.from_numpy(clip.query_xy).float(), torch.from_numpy(clip.query_t).long()
    anchor, seen_from = starts(clip, cached.intrinsics.float(), cached.extrinsics.float())
    near = torch.nonzero(seen_from.norm(dim=-1) <= old.REACH)[:, 0]
    given = len(clip.frames)
    predictor = old.Predictor(run.model, run.judging(device, cutoff=given, fill=args.fill))
    pred = anchor[None].expand(clip.length, -1, -1).clone()
    for part in chunks(len(near), args.chunk):
        idx = near[part]
        n = len(idx)
        asked = replace(cached, traj=anchor[idx][None].expand(T, n, 3).clone(), anchor=anchor[idx],
                        visibility=torch.zeros(T, n, dtype=torch.bool), query_uv=uv[idx], query_t=t[idx],
                        segment=None, centre=None, id_card=cached.id_card.new_zeros(n, cached.id_card.shape[1]))
        b = default_collate([old.ClipDataset([asked], n, resample=False, frames=args.frames)[0]])
        b["frames"] = old.black_out(b["frames"], old.visual_mask(b, torch.tensor([given])))
        predictor.served = index
        out = predictor(b)
        if out.tracks.shape[2] != n:
            raise ValueError(f"clip {clip.name}: {n} points asked, {out.tracks.shape[2]} answered")
        pred[:, idx] = old.to_metres(out.tracks.float(), out.batch)[0].cpu()
    return pred.double().numpy(), len(near), len(anchor)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--fill", type=int, default=1000)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--clips", type=int)
    p.add_argument("--start", required=True, choices=STARTS)
    p.add_argument("--split", default="val", choices=("val", "adt"))
    p.add_argument("--merge", action="store_true")
    p.add_argument("--against", type=Path)
    args = p.parse_args()
    if args.merge:
        if start_of(args.out) != start_of(args.against):
            raise SystemExit(f"{args.out} is from the {start_of(args.out)} start, {args.against} from the {start_of(args.against)} one")
        read = lambda folder: {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))}
        per, ref = read(args.out), read(args.against)
        print(f"{start_of(args.out)} start")
        print(len(per), "clips")
        print(table({"points_1000_follow_fit": summary(list(per.values())), "TAPIP3D": summary(list(ref.values()))}))
        print(gaps({"minus TAPIP3D, paired": paired(per, ref)}))
        return
    old = old_code(args.old)
    device = torch.device("cuda")
    run = old.Run.load(args.ckpt, device)
    print(f"step {run.step} of {args.ckpt}, chunks of {args.chunk} asked filled to {args.fill}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    keep_start(args.out, args.start)
    names = split(args.data, args.split)[: args.clips]
    for path, (clip, truth) in zip(names[args.shard :: args.shards], stream(names[args.shard :: args.shards], args.start)):
        started = time.time()
        pred, near, asked = predict(old, run, device, clip, names.index(path), args)
        np.save(args.out / f"{clip.name}.npy", pred)
        s = score(pred, truth)
        (args.out / f"{clip.name}.json").write_text(json.dumps(s))
        print(clip.name, f"{near} of {asked} points tracked, {time.time() - started:.0f} s",
              {k: round(v, 3) for k, v in s.items() if not k.endswith("_n")}, flush=True)


if __name__ == "__main__":
    main()
