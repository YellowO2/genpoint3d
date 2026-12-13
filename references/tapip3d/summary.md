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

From the code (13 Dec 2026)

- Iterations (models/point_tracker_3d.py, _forward_window): train_iters 4, eval_iters 6 (configs/tapip3d.yaml). coords and visibs are detached and cloned at the start of every iteration, the update is added: coords = coords + delta (3D, in the normalized space), visibs = visibs + delta. Float32 coords, bf16 for the rest.
- Windows: seq_len 16, step 8 (half overlap), streaming_forward; the overlap of the previous window initialises the next, the last frame is repeated for the new half. Train clips are 24 frames, 384 trajectories (kubric_24frames_384trajs). Gradient does not flow between windows in effect (detach at every iteration), and streaming_backward does a backward per iteration with retain_graph, then one pass through the CNN features (engine.py, train_eval.py train_one_step).
- Features (models/corr_features/knn_feature_4d_optimized.py): CoTracker CNN (configs/model/encoder, output 128, stride 4, pretrained, freeze none), full frame, features L2-normalised (in_norm), 4 levels by avg_pool 2; depth/pcd taken at feature resolution by nearest. Around the current 3D point: the 32 nearest map points in 3D (k_neighbors 32, pointops.knnquery), their features and 3D offsets to the point, a posenc MLP (3 layers, 128) on offsets and a 1-head attention block (dim 128), against the same 32-neighbour support at the query frame. No pixel window.
- Positional encodings: posenc (Fourier, cotracker_utils.py) of relative coords forward and backward, degrees -2 to 14, and of the normalized pixel coords (use_uv_input true), same degrees; 1D sin/cos time embedding of length seq_len, interpolated. Updater input_dim 777, hidden 384, space 3 and time 3 layers, 64 virtual tracks, output 5 (dxyz, dvis, one spare).
- Loss (training/criterion.py): L2 norm of the 3D error (loss_type l21) in the camera-local frame, times focal / depth (scale_loss_by_depth true), gamma 0.8 over iterations (gamma^(n-1-i)); traj_weight 0.005; visibility BCE with logits, weight 0.015, over the same gamma weights. traj_visible and traj_invisible weights are 0.
- Optimizer (configs/tapip3d.yaml): AdamW lr 5e-4, wd 5e-4, scheduler constant, max_grad_norm 10, batch size 1, bf16.


How much was read

Code read: tapip3d/repo (configs/dataset/train/kubric_base.yaml, evaluation/metrics.py, evaluation/tapvid3d_metrics.py). Paper Table 1 numbers as quoted. Date of reading not recorded in the old README.

Also read, 13 Dec 2026: configs/tapip3d.yaml and configs/model, models/point_tracker_3d.py, models/corr_features/knn_feature_4d_optimized.py, training/criterion.py, training/engine.py, train_eval.py (partly).

For us, training settings: the LR schedule and EMA here are for the final run only; the design-stage runs keep a constant LR (README, "Which training settings ... belong to which runs").
