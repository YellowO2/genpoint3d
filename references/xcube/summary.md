# XCube

Source: arXiv 2312.03806, CVPR 2024. Code and weights out (github nv-tlabs/XCube, Hugging Face xrenaa/XCube).

What it does

Generates sparse voxel grids with attributes in a coarse-to-fine hierarchy (VDB framework). Each level has a sparse-structure VAE and a latent diffusion model. Not latent-free: the latent sits on the coarser level's voxels (dim 16 coarse, 8 fine), not a global code.

Key numbers

- Hierarchy (table:shapenet setup): 16^3, 128^3, 512^3 for ShapeNet; 32^3, 256^3, 1024^3 for Waymo. Fine TSDF attributes at the last level.
- Sizes (supplement): coarse diffusion 691M (ShapeNet), 1.5B (Objaverse), 702M (Waymo); fine diffusion 79.6M; VAEs 59.6M coarse, 3.8M fine. OctFusion quotes about 1.6B total.
- 1-NNA CD/EMD (table:shapenet, lower is better): airplane 52.85/49.75, chair 53.99/48.60, car 57.96/54.43; LAS-Diffusion 71.29/56.93, 55.17/55.02, 75.03/72.10.
- Base level (table:ablation, chair): 16^3 to 512^3 directly 59.31/57.46; with a 128^3 middle level 53.99/48.60. 16^3 base is enough.
- Time about 30 s per object; sampling is v-prediction, DDIM, trained at 1000 steps. 8 V100 or A100.
- Completion: Waymo single scan, qualitative only. The scan is voxelised by a point encoder and concatenated with the latent feature; previous-level grid is also concatenated. Observed part not kept exact. No number.

For our design

Too big and slow for our small-model goal, and no completion number. Useful only as the reference for hierarchical sparse voxels and the finding that a 16^3 base plus one refinement level is enough.

How much was read

TeX: method, experiments, supplement. Completion read only as text.
