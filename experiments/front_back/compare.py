import sys
from pathlib import Path

import numpy as np

OUT, ARMS = Path.home() / "outputs/front_back", sys.argv[2].split(",")
meta = np.load(Path.home() / "scratch/cache/front_back/info.npz", allow_pickle=True)
scans = np.array([n[:2] == "b9" for n in meta["names"]])
NAMES = ["front", "back", "facing front", "facing back", "place", "overlap", "front alone"]


def table(arm, seed, floor, kind):
    rows = [r for r in np.load(OUT / f"{arm}_{seed}.npz", allow_pickle=True)["rows"] if (r[2] == "floor") == floor and (kind is None or scans[r[0]] == kind)]
    return np.array([r[0] for r in rows]), np.array([r[4:] for r in rows], float)


for floor in (False, True):
    for kind, title in ((None, "all"), (True, "scans"), (False, "kubric")):
        print("\nFLOOR" if floor else "\nTHINGS", title)
        for seed in map(int, sys.argv[1].split(",")):
            photo, base = table(ARMS[0], seed, floor, kind)
            for arm in ARMS:
                _, mine = table(arm, seed, floor, kind)
                said = []
                for k, name in enumerate(NAMES):
                    if floor and k in (1, 3, 5, 6):
                        continue
                    gap = np.array([np.nanmean((mine - base)[photo == p, k]) for p in np.unique(photo)])
                    gap = gap[np.isfinite(gap)]
                    said.append(f"{name} {np.nanmean(mine[:, k]):.4f} ({gap.mean():+.4f} +-{gap.std() / len(gap) ** .5:.4f})")
                print(f"{arm:14s} {seed} n={len(mine)} " + "  ".join(said))
