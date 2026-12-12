# MOTPose

Source: arXiv 2403.09309 (Periyasamy, Behnke, ICRA 2024).

What it does

RGB video, DETR-style: N learned object queries (30 on SynPick, 20 on YCB-Video), Hungarian matching on class and 2D box, each query outputs class (with no-object), box, keypoints, translation and rotation. Temporal fusion cross-attends each frame's queries to the previous 7 frames' embeddings (T = 8). Each frame is a fresh set prediction: no identity carried across frames.

Key numbers

YCB-Video AUC ADD-S 91.2, ADD(-S) 84.5 at 30 fps; without temporal fusion 90.3, 83.2 at 59 fps. SynPick: 82.0 / 77.1 vs 80.8 / 74.2 without fusion; cardinality error 0.021 to 0.005.

For our design

Queries to an object flag plus 6D pose per frame with Hungarian matching works, but it is class-specific (known YCB objects), RGB only, and has no track identity. No code found.

How much was read

TeX through a Sonnet search agent (13 Dec 2026).
