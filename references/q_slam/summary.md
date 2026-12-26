# Q-SLAM: each SAM piece is one curved surface, and its depth is read back from it

2403.08125, CoRL 2024. Read 26 Dec 2026 from TeX: method, ablations, limits, part of the supplement.

The network's depth is not changed. DROID-SLAM gives rough depth, SAM cuts the picture into pieces, and one general quadric (squared, crossed and linear terms, so planes, cylinders, ovals and bowls are all inside it) is fitted to each piece's points by least squares. Each pixel's depth is then solved from its piece's quadric. A piece is used only if it is over 200 pixels and the fit's R2 is above 0.85 (supplement, Segmentation and Quadric Fitting); the rest keep their depth.

| Replica, rooms | without the quadric correction | with |
| --- | --- | --- |
| depth L1, cm, all 8 (ablation table) | 3.23 | 2.76 |
| depth L1, cm, office0 (supplement) | 5.63 | 3.29 |

These are rendered depths after mapping, not the raw depth. Correction takes 143 ms a frame.

Limits, their words: the quadric assumption "is not ubiquitous, especially for complex structures in outdoor scenarios", and smoothing "heavily relies on the segmentation results". KITTI is pictures only. No number on thin things; small pieces are skipped. No code link found.

For us: the closest to one tag, one curved surface, depth from the ray. The grouping is hard masks from outside, and the fit is after the network, not learned.
