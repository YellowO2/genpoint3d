"""Step 3 test: chamfer as a share of size and IoU of filled volumes, whole, on the seen side and on the never-seen side."""

import numpy as np
import trimesh
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes
from scipy.spatial import cKDTree

from genpoint3d.evaluate.shape.MeshScore import MeshScore
from genpoint3d.model.shape.tools.cubes import GRID

SAMPLES, CHAMFER_SAMPLES, MARGIN = 400000, 100000, 1.05
UNSEEN_SHARE, COVERED_SHARE, SEEN_SHARE = 0.05, 0.02, 0.01


def surface(vertices, faces):
    return trimesh.sample.sample_surface(trimesh.Trimesh(vertices, faces, process=False), SAMPLES, seed=0)[0]


def _filled(points, low, side):
    index = np.clip(np.floor((points - low) / side * GRID).astype(np.int64), 0, GRID - 1)
    shell = np.zeros((GRID,) * 3, bool)
    shell[tuple(index.T)] = True
    return binary_erosion(binary_fill_holes(binary_dilation(shell)), border_value=0) | shell


def _first(points, count):
    return points[np.random.default_rng(0).permutation(len(points))[:count]]


def score(made, true, seen, size):
    made_tree, true_tree, seen_tree = cKDTree(made), cKDTree(true), cKDTree(seen)
    true_some, made_some = _first(true, CHAMFER_SAMPLES), _first(made, CHAMFER_SAMPLES)
    true_gap, made_gap = made_tree.query(true_some)[0], true_tree.query(made_some)[0]
    chamfer = 0.5 * (made_gap.mean() + true_gap.mean())
    true_from_seen, made_from_seen = seen_tree.query(true_some)[0], seen_tree.query(made_some)[0]
    true_unseen, made_unseen = true_from_seen > UNSEEN_SHARE * size, made_from_seen > UNSEEN_SHARE * size
    true_seen, made_seen = true_from_seen < SEEN_SHARE * size, made_from_seen < SEEN_SHARE * size
    seen_side = 0.5 * (true_gap[true_seen].mean() + made_gap[made_seen].mean()) / size
    if true_unseen.any():
        made_part = made_gap[made_unseen].mean() if made_unseen.any() else true_gap[true_unseen].mean()
        unseen = 0.5 * (true_gap[true_unseen].mean() + made_part) / size
        covered = float((true_gap[true_unseen] < COVERED_SHARE * size).mean())
    else:
        unseen, covered = float("nan"), float("nan")
    both = np.concatenate([made, true])
    side = float((both.max(0) - both.min(0)).max() * MARGIN)
    low = (both.max(0) + both.min(0)) / 2 - side / 2
    a, b = _filled(made, low, side), _filled(true, low, side)
    return MeshScore(float(chamfer / size), float((a & b).sum() / (a | b).sum()), float(unseen), covered, float(seen_side))
