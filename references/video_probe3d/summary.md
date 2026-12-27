# Probe of 3D in video models

Source: arXiv 2512.19949 (CVPR 2026). TeX read in part.

What it does

Frozen features of image, video and 3D models, the same small readout for points, depth and camera.

Key numbers

- CO3Dv2, point error / camera AUC@5: DINOv2 0.559 / 0.051, V-JEPA 0.439 / 0.076, WAN2.1-14B 0.284 / 0.200, Fast3R 0.262 / 0.272.
- DL3DV point error: WAN2.1-14B best, 1.051.
- Whole-scene geometry only; no object shape or pose.

Read further on 27 Dec 2026

- DL3DV point error: DINOv2 2.814, V-JEPA 1.576, Fast3R 1.379, WAN2.1-14B 1.051: seeing other frames helps whole-scene geometry. DINOv2's depth alone stays competitive.
- VGGT trained on frozen WAN features beats VGGT with tuned DINO in their small-data setting, with under 10% of the data (supplement, data scaling).
- DINOv2 and V-JEPA match points across views well yet read 3D worse: matching is not a stand-in for 3D (supplement).
