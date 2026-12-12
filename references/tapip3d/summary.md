# TAPIP3D

Source: arXiv 2504.14717, code zbw001/TAPIP3D

What it does

3D point tracker. Our Kubric data and our metric both come from it.

Details, copied from the old README

| TAPIP3D | arXiv 2504.14717 | `zbw001/TAPIP3D` | Our Kubric data and our metric both come from it. |

TAPIP3D (`tapip3d/repo`)
- Picks which points to track as CoTracker does: any point visible in the first or the middle frame (`configs/dataset/train/kubric_base.yaml`, `traj_mode`). No preference for moving points.
- Scores with the global median rescale, and with intrinsics resized so the short side is 256 px (`evaluation/metrics.py`). The pixel thresholds are defined at that size.
- Trains at 384x512 on 384 tracks per clip, with flips, crops, blur and colour jitter.

TAPVid-3D, real video with estimated depth (TAPIP3D, Table 1), far harder: TAPIP3D AJ3D 18.8 / APD3D 27.4, DELTA 17.8 / 26.3, CoTracker3 + M-SaM 17.3 / 25.9.

The metric (TAPIP3D `evaluation/tapvid3d_metrics.py`, ours in `genpoint3d/week14/train/tools/metrics.py`): the share of points within 1, 2, 4, 8, 16 px thresholds back-projected into 3D by depth (a far point gets a larger tolerance), averaged: APD3D. AJ3D also needs visibility right, so APD is always at or above AJ. Scored after a global median rescale, as TAPIP3D does.

For our design

Source of our metric and Kubric data. Pixel thresholds are defined at a 256 px short side, which our scoring must copy (see docs/design.md and genpoint3d/evaluate/score.py).

How much was read

Code read: tapip3d/repo (configs/dataset/train/kubric_base.yaml, evaluation/metrics.py, evaluation/tapvid3d_metrics.py). Paper Table 1 numbers as quoted. Date of reading not recorded in the old README.
