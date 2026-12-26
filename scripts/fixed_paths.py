import argparse
from multiprocessing import Pool

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from genpoint3d.model.data import listed
from genpoint3d.model.shape_slots import FIXED_PATHS, SLOTS, true_groups


def true_paths(name):
    torch.set_num_threads(1)
    return true_groups(name, False, False)["shifts"].numpy()


def matched(paths, clips):
    for clip in clips:
        off = (paths[:, None] - clip).norm(dim=-1).mean(-1)
        yield *linear_sum_assignment(off), off


def middle(paths):
    at = paths.mean(0)
    for _ in range(20):
        near = 1 / (paths - at).norm(dim=-1, keepdim=True).clamp_min(1e-3)
        at = (near * paths).sum(0) / near.sum(0)
    return at


def body_place(paths, clips):
    return 100 * np.mean([off[p, g][g < off.shape[1] - 1].mean() for p, g, off in matched(paths, clips)])


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--train", nargs="+", default=["genpoint3d/inputs/train1462.txt"])
    args.add_argument("--val", nargs="+", default=["genpoint3d/inputs/val20.txt"])
    args.add_argument("--rounds", type=int, default=25)
    args = args.parse_args()
    torch.manual_seed(0)
    with Pool(6) as pool:
        train, val = ([torch.from_numpy(paths) for paths in pool.map(true_paths, listed(names))] for names in (args.train, args.val))
    every = torch.cat(train)
    paths = every[torch.randperm(len(every))[:SLOTS]]
    for _ in range(args.rounds):
        owned = [[] for _ in paths]
        for (path, group, _), clip in zip(matched(paths, train), train):
            for p, g in zip(path, group):
                owned[p].append(clip[g])
        paths = torch.stack([middle(torch.stack(some)) if some else path for some, path in zip(owned, paths)])
        print(f"no-video place in cm: train {body_place(paths, train):.1f} val {body_place(paths, val):.1f}", flush=True)
    np.save(FIXED_PATHS, paths.numpy())
