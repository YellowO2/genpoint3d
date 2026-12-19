AB3DMOT (2008.08063): Kalman filter with constant velocity, 3D IoU, Hungarian. Baseline only; zero-overlap boxes cannot match, so fast objects fail at 2 Hz.
Code (AB3DMOT_libs/model.py, KITTI settings): Car hungarian, giou_3d, thres -0.2, min_hits 3, max_age 2; Pedestrian greedy, giou_3d, -0.4, min_hits 1, max_age 4. nuScenes values not read.
KITTI: sAMOTA 93.28, AMOTA 45.43, MOTA 86.24, IDS 0, 207 FPS.
Read: abstract, comparison table, model.py grep.
