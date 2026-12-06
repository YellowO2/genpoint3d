"""A copy of a feature cache with other points in each clip, keeping all that does not depend on which
points there are (the DINOv3 tokens, the patch positions, the cameras); a point's look is read from the
cached tokens of its query frame. The points come from one of:

  --points DIR  each old Kubric clip's own points from its MOVi-F twin (scripts/movi_points.py); a clip
                with no points file is left out
  --raw DIR     every track of the raw clip seen in frame 0, read and reframed as the prepare step does

val.txt goes along; clips already in the destination are skipped.

  python scripts/swap_points.py --src CACHE --points DIR --dst CACHE
  python scripts/swap_points.py --src CACHE --raw DATA --dst CACHE

On NSCC, --points is run by scripts/own_points.pbs; --raw as the dense cache was made:
  qsub -N swap_points -l select=1:ncpus=16:mem=64gb -l walltime=02:00:00 -v CMD="KUBRIC_READ_WORKERS=2 python scripts/swap_points.py --src ~/scratch/cache/kubric_ctr --raw ~/scratch/kubric --dst ~/scratch/cache/kubric_dense" scripts/run.pbs
"""

import argparse
import dataclasses
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np
import torch

from genpoint3d.CachedClip import CachedClip
from genpoint3d.prepare.KubricSequenceDataset import KubricSequenceDataset
from genpoint3d.prepare.transform import transform
from genpoint3d.tools.feature_lookup import id_cards
from genpoint3d.tools.kubric_models import FLIP
from genpoint3d.harness.score import transform
from genpoint3d.train.tools.camera import to_pixels


def own_points(clip: CachedClip, points: Path) -> tuple[dict, float]:
    o = np.load(points / f"{clip.seq_id}.npz")
    e0 = np.linalg.inv(o["matrix_world"][0].astype(np.float64))
    to_cam0 = lambda x: torch.from_numpy((x.astype(np.float64) @ e0[:3, :3].T + e0[:3, 3]) @ FLIP.T).transpose(0, 1).float()
    traj, q = to_cam0(o["traj_3d"]), torch.from_numpy(o["queries"][:, 0]).long()
    uv = to_pixels(transform(traj, clip.extrinsics.float()), clip.intrinsics.float())
    theirs = torch.from_numpy(o["coords"]).transpose(0, 1) * (clip.hw[1] / 256)
    seen = torch.from_numpy(~o["occluded"]).T
    off = float((uv - theirs)[seen].norm(dim=-1).median())
    if off > 1:
        print(f"  {clip.seq_id}: its cameras put the points {off:.2f} px from MOVi-F's", flush=True)
    n = torch.arange(len(q))
    return dict(traj=traj, visibility=seen, query_uv=uv[q, n], query_t=q,
                segment=torch.from_numpy(o["segment"]).long(), centre=to_cam0(o["centre_3d"])), off


def raw_points(clip: CachedClip, raw: Path) -> tuple[dict, float]:
    x = transform(KubricSequenceDataset(str(raw), [clip.seq_id], num_query_points=None)[0])
    keep = x.visibility[0]
    traj = x.traj[:, keep]
    gap = (traj[0][:, None] - clip.anchor[None]).norm(dim=-1).min(dim=0).values.max().item()
    if gap > 1e-3:
        raise ValueError(f"{clip.seq_id}: a cached point is {gap:.1e} m from every raw one")
    return dict(traj=traj, visibility=x.visibility[:, keep], query_uv=x.query_uv[keep],
                query_t=torch.zeros(int(keep.sum()), dtype=torch.long),
                segment=None if x.segment is None else x.segment[keep],
                centre=None if x.centre is None else x.centre[:, keep]), gap


def swap(job) -> tuple[str, int, float]:
    src, source, where, dst = job
    clip = CachedClip.from_dict(torch.load(src, weights_only=False))
    new, check = (own_points if source == "points" else raw_points)(clip, where)
    q, n = new["query_t"], torch.arange(len(new["query_t"]))
    clip = dataclasses.replace(clip, **new, anchor=new["traj"][q, n],
                              id_card=id_cards(clip.context, q, new["query_uv"], clip.hw).half())
    tmp = dst / f".{src.stem}.tmp"
    torch.save(clip.to_dict(), tmp)
    tmp.rename(dst / src.name)
    return src.stem, len(q), check


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--points", help="scripts/movi_points.py's output")
    source.add_argument("--raw", help="the raw Kubric root the cache was built from")
    p.add_argument("--dst", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    kind, where = ("points", args.points) if args.points else ("raw", args.raw)
    src, where, dst = Path(args.src).expanduser(), Path(where).expanduser(), Path(args.dst).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    if (src / "val.txt").exists():
        shutil.copy(src / "val.txt", dst / "val.txt")
    clips = sorted(src.glob("*.pt"))[: args.limit or None]
    has = [c for c in clips if kind == "raw" or (where / f"{c.stem}.npz").exists()]
    todo = [(c, kind, where, dst) for c in has if not (dst / c.name).exists()]
    print(f"{len(clips)} clips, {len(has)} with points, {len(todo)} to do", flush=True)
    counts, checks = [], []
    with mp.Pool(args.workers) as pool:
        for name, n, check in pool.imap_unordered(swap, todo):
            counts.append(n)
            checks.append(check)
    if counts:
        print(f"points a clip: median {int(np.median(counts))}, least {min(counts)}, most {max(counts)}; "
              f"{'the clip cameras against MOVi-F, px' if kind == 'points' else 'cached points from the raw ones, m'}: "
              f"median {np.median(checks):.3g}, worst {max(checks):.3g}", flush=True)
