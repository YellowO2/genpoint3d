"""Step 2, look: each seen body's pose, its whole shape fitted to the depth points of its mask, pulled weakly to where play put it."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from genpoint3d.train.tools.kabsch import kabsch

ICP_STEPS = 15
KEEP = 0.9
PULL, LEAST_PULL = 0.05, 30.0


def pose(turn, place):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = turn, place
    return out


def posed(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def misfit(tree, T, points):
    return float(np.median(tree.query((points - T[:3, 3]) @ T[:3, :3])[0]))


def icp(tree, surface, points, T, anchor, steps):
    pull = max(PULL * len(points), LEAST_PULL) / len(surface)
    for _ in range(steps):
        gap, nearest = tree.query((points - T[:3, 3]) @ T[:3, :3])
        keep = gap <= np.quantile(gap, KEEP)
        src = np.concatenate([surface[nearest[keep]], surface])
        dst = np.concatenate([points[keep], anchor])
        w = np.concatenate([np.ones(int(keep.sum())), np.full(len(surface), pull)])
        R, ms, md, _ = (x.numpy() for x in kabsch(torch.from_numpy(w), torch.from_numpy(src), torch.from_numpy(dst)))
        T = pose(R, md - R @ ms)
    return T


def fitted(tree: cKDTree, surface: np.ndarray, points: np.ndarray, played: np.ndarray) -> tuple:
    T = icp(tree, surface, points, played, posed(played, surface), ICP_STEPS)
    return T, misfit(tree, T, points)


INLIER_M, HYPOTHESES, LEAST_INLIERS = 0.02, 64, 8


def anchored_fit(local, now, start, rng):
    def inliers(T):
        return np.linalg.norm(posed(T, local) - now, axis=-1) < INLIER_M

    def fit(keep):
        R, ms, md, _ = kabsch(torch.ones(int(keep.sum()), dtype=torch.float64), torch.from_numpy(local[keep]), torch.from_numpy(now[keep]))
        R, ms, md = R.numpy(), ms.numpy(), md.numpy()
        return pose(R, md - R @ ms)

    if len(local) < 3:
        return start, 0
    best = inliers(start)
    for _ in range(HYPOTHESES):
        pick = np.zeros(len(local), bool)
        pick[rng.choice(len(local), 3, replace=False)] = True
        found = inliers(fit(pick))
        if found.sum() > best.sum():
            best = found
    if best.sum() < 3:
        return start, int(best.sum())
    T = fit(best)
    return T, int(inliers(T).sum())
