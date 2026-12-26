# Gamma-from-Mono (2512.04303, 3DV 2026)

What it does: one image to one flat road for the whole picture, plus, per pixel, height above that road divided by depth. Learns from driving video, needs only the camera's height.

Numbers
- Road close-ups, RSRD (tab:main_tab:rsrd): height-to-depth error 0.009 against Monodepth2 0.015, Depth Pro 0.016 and MoGe-2 0.027 (the last two scaled to the truth); depth Abs Rel 0.034 against MoGe-2 0.037 scaled. It was trained on that set, they were not.
- KITTI up to 80 m: Abs Rel 0.085 against GroCo 0.089, MoGe-2 0.180 unscaled; RMSE 4.082, worse than Depth Pro 3.721.
- Without the loss that holds the road's facing it collapses, Abs Rel 0.937 (ablation text).

For us: one shared road gives a flatter road with 8.9M parameters. Nothing on poles.

No code link in the paper. Read: tables and method.
