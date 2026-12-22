# Uni-3D, and panoptic 3D scene reconstruction

Source: Uni-3D, ICCV 2023, github.com/mlpc-ucsd/Uni-3D (Apache-2.0, weights out, last push Feb 2024; PDF text in source/). Same task: Dahnert et al. 2111.02444 (NeurIPS 2021, dahnert_panoptic3d/), BUOL 2306.00965 (CVPR 2023, buol/, MIT code), NVPanoptix-3D (NVIDIA model card, Nov 2025, nvpanoptix3d/).

What it does

One image, no given masks, one network: every object plus walls and floor, as voxels in the camera's view. A Mask2Former-style 2D network (ResNet-50, 100 learned queries, 9 decoder layers) gives masks and depth; the same queries become the kernels that cut the objects out of a 3D volume (256^3, 3 cm). Predictions are paired with true objects by bipartite matching on class and mask in 2D, and that pairing is reused for depth and 3D. The scene surface is one distance field for everything, not one shape per query.

Key numbers

- 3D-Front, PRQ all (Table 2): Dahnert 42.60, Uni-3D 52.48, with multi-scale features 53.54. BUOL 54.01 (its tab:sota). Matterport, real: Dahnert 7.01 and Uni-3D 8.21 (Uni-3D Table 3), BUOL 14.47 (its own table), Uni-3D 16.58 (its README, later weights): not one setting.
- Depth beside segments (Table 1, RMSE all / things / stuff): Dahnert 0.10 / 0.14 / 0.08, Uni-3D 0.12 / 0.15 / 0.09. Better segments (things PQ 80.19 against 68.39) did not come with better depth. The backbones differ, so it is not a clean test.
- True depth lifts PRQ by 3.65, the most of any row in Table 5; removing the semantic map costs 0.33.
- Random queries in place of the learned 2D ones: things drop 0.96, walls and floor 0.15 (Table 6).
- Training: 2D 160K steps at batch 16, then 3D 110K steps at batch 8; image 320 x 240; 4,389 training images; README commands use 8 GPUs.
- BUOL does not match: it groups voxels by predicted offsets to 2D object centres.
- NVPanoptix-3D: Uni-3D with a VGGT backbone and BUOL's lifting, 1.4B parameters, at least 40 GB to train and 30 GB to run, non-commercial; the card gives no comparison.

Quotes

- Limitations: "its performance may degrade in certain cases where large areas are occluded or only a limited portion of an instance is observable".

For our design

The published small form of queries that hold whole objects plus the scene, from one image. Its shapes are voxels at 3 cm, too coarse for thin things.

How much was read

Uni-3D: method and results text, all tables, repo README and one config. BUOL and Dahnert: method, main tables. NVPanoptix-3D: model card only.
