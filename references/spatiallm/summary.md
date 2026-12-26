# SpatialLM

Source: arXiv 2506.07491 (NeurIPS 2025), TeX in source/. Code and weights: github.com/manycore-research/SpatialLM. Read: tables, section C, limits.

A language model reads a room's point cloud and writes walls, doors, windows and boxes as text, the SceneScript idea.

Numbers: Structured3D layout F1 at IoU 0.25 / 0.5 94.3 / 93.5 (SceneScript 90.4 / 89.2), only 59.9 / 44.7 without training there; ScanNet boxes 65.6 / 52.6. On 107 room videos through MASt3R-SLAM, walls about 68 to 69, doors 43 to 46, windows 44 to 47 (README); those videos are rendered, not filmed (section C).

For us: one quick pass, weights out, but rooms only and boxes for things. No street version found.
