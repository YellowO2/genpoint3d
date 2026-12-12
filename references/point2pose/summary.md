# Point2Pose

arXiv 2604.10415, ECCV 2026. Code github.com/jhua528/point-to-pose. Read from TeX (main_arxiv.tex), 12 Dec 2026.

## What it does

Causal 6D tracking of several unknown rigid objects at once from RGB-D video, no mesh.

- A user clicks a few points per object; SAM2 turns them into masks.
- One 2D point tracker (CoTracker or TAPIR) tracks all query points of all objects in one pass.
- Per object: a keypoint map, multi-hypothesis RANSAC with SVD, the best hypothesis picked against the object's TSDF, then SDF refinement (Levenberg-Marquardt), then a GTSAM factor graph.
- The shape is an online TSDF of what was seen. No learning of its own, nothing imagined for the hidden side, no motion model.
- Hiding: the long-range 2D tracks carry the object through full occlusion. Ablation: 5 of 5 occlusion events recovered; with points dropped after 10 hidden frames, 0 of 5.

## Numbers, ADD-S / ADD AUC

| Set | FoundationPose (CAD given) | BundleSDF | Point2Pose |
|---|---|---|---|
| HO3D v3 | 97.16 / 93.40 (one sequence failed) | 93.34 / 87.36 | 94.63 / 80.79 |
| YCBInEOAT | 96.00 / 92.48 | 94.51 / 89.07 | 92.67 / 85.11 |
| YCBMultiTrack-Real (theirs, mocap) | 42.49 / 35.23 | 62.08 / 42.34 | 89.43 / 74.17 |
| YCBMultiTrack-Synthetic | 98.39 / 97.58 | 76.74 / 63.05 | 88.67 / 77.94 |

Shape, chamfer on HO3D: BundleSDF 0.58 cm, Point2Pose 1.02 cm.

These are the only FoundationPose HO3D numbers we have (FoundationPose's own paper has none).

## Speed and credibility

- 2 to 10 Hz, set by the point tracker; memory grows with the number of objects and points.
- Paper and code out, ECCV 2026. The multi-object set is their own; the gain over FoundationPose comes on it, while on HO3D and YCBInEOAT FoundationPose with CAD stays ahead.
- Limits they state: textureless surfaces, noisy masks, TSDF fidelity.

## For us

Closest released work to "many objects at once, kept through hiding" around a FoundationPose-like tracker, but a pipeline: masks from clicks, no learned whole shape, no physics.
