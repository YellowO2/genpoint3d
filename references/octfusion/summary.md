# OctFusion

Source: arXiv 2408.14732, SGP/CGF 2025. Code and weights out (github octree-nn/octfusion, pretrained links in README, updated 2025-07).

What it does

Octree diffusion for shape generation. A dual-octree VAE puts a 3-dim latent on each leaf of a 64^3 octree, and a shared MLP with partition of unity decodes it to a continuous SDF, up to 1024^3. One octree U-Net (weights shared across levels) predicts both the split signals (16^3 level) and the leaf latents. Generation only: unconditional, category, text, image. No completion.

Key numbers

- Parameters 33.03M, against 57M LAS-Diffusion and 1.6B XCube (training-cost table). 3 days on 4 RTX 4090.
- 50 steps, x0 prediction, mesh in under 2.5 s on an RTX 4090.
- Shading FID, unconditional (tab:comparison): chair 16.15, airplane 24.29, car 78.00, table 17.19, rifle 30.56; LAS-Diffusion 20.45, 32.71, 80.55, 17.25, 44.93; XCube 18.07, 19.08, 80.00.
- One forward pass, batch 1, 4090 (tab:efficiancy): OctFusion 48.2 ms and 0.69 GB; LAS-Diffusion 66.1 ms and 1.06 GB; XCube 135.3 ms and 12.76 GB. Stage-2 nodes: 11,634 vs 124,156 and 74,761.

For our design

The smallest octree generator with real numbers and open weights. Small latent is on leaves, so not strictly latent-free. JoVox (below) reports beating it on the same ShapeNet splits.

How much was read

TeX src/: abstract, method, efficiency and comparison tables.
