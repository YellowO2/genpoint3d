# MoCA4D

Source: arXiv 2611.34370 (Nov 2026). No code link found.

What it does

Monocular 3D box tracking from video, 2D box prompts and intrinsics, on a frozen Depth Anything 3 backbone. A dynamic branch has camera queries (shared by all objects) and one object query per box. Each object query is conditioned on its box prompt and its previous 3D centre, reads 7 x 7 RoI-Align tokens from inside its box through a gated cross-attention, and outputs a rotation (6D) and a displacement at the previous centre, so translation is d + (I - R) c. Trained on MOVi-F for motion.

Key numbers

- MOVi-F rigid motion, causal, reset every 8 transitions (4_Experiments.tex, tab:movif-object-dynamics-reset8): EPE 0.219, IoU 0.717, rotation error 2.88 deg, against offline SM4RT 0.233 / 0.688 / 3.96, 4RC 0.289, TAPIP3D + DA3 1.24.
- ADT 109 moving objects and AV2: lower centre motion error than Kalman filtering of the same boxes, 38.7% on ADT.

For our design

- The per-object query we want, made to follow its object by giving it a location: its previous centre and local tokens from its own region. The pivot-at-previous-centre form matches our centre loss idea, but as an input, not only a label.
- Needs a box per object per frame, which we do not give; our slots would have to make their own region (from their previous pose).

Read: method (dynamic branch), MOVi-F and tracking tables. Not read: supplement.

Training and motion output (22 Dec 2026, experiments and supplement)

- Frozen DA3-Large; the dynamic branch (35.2M) trains on 5,737 MOVi-F scenes, 4,500 updates of 32 scenes, lr 5e-5, weight decay 0.01, gradient clip 1.0, EMA. No augmentation mentioned.
- Motion is regressed frame to frame as 6D rotation and displacement of the object's previous centre, t = d + (I - R)c, from region tokens of both frames and soft matches between them; losses on rotation, displacement, box corners (0.1) and flow.
- Camera and object motion apart 1.197 m centre error, together 1.267. No ablation of centre against origin.
