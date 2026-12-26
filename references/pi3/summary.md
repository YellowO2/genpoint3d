# pi3

Source: arXiv 2507.13347, TeX in source/. Read: method and the training and ablation parts of the appendix (27 Dec 2026).

Depth and camera from any number of images, no reference frame: each view's points in its own camera, and a pose per view judged only by relative poses. Pi4's base.

How it was trained

- Starts from VGGT weights, encoder frozen, attention layers trained. 15 datasets, 2 stages of 80 epochs of 800 steps, OneCycle, lr 5e-5.
- Loss: one best scale fitted per sequence (ROE), points L1 weighted by 1/depth, normals, confidence 0.05, camera 0.1 with translation times 100.
- From scratch it is a cold start: a side head for global points fixed it, ETH3D accuracy error 0.618 to 0.418 (appendix).
- Ablation, ETH3D accuracy error: baseline 0.229, scale-free points 0.197, with reference-free cameras too 0.131.

For us: the reasons behind Pi4's losses; no objects, no motion.
