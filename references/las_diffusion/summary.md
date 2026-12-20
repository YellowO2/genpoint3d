# LAS-Diffusion

Source: arXiv 2305.04461, SIGGRAPH Asia 2023. Code and weights out (github Zhengxinyang/LAS-Diffusion, ckpts on Google Drive; last push 2023-09).

What it does

Latent-free two-stage shape generation from a sketch or category. Stage 1 diffuses a dense 64^3 occupancy shell with a 3D conv U-Net (5 levels, channels 32 to 256). Stage 2 diffuses SDF values only on the sparse voxels inside the occupied cells, one split finer (128^3), with an octree-conv U-Net (4 levels). Self-conditioning, x0 prediction.

Key numbers

- Total 57M parameters (quoted by OctFusion). 50 DDPM steps, about 10 s per shape on a 1080 Ti.
- Shading FID, single category (tab:fid): chair 20.45, airplane 32.71, car 80.55, table 17.25, rifle 44.93.
- Condition: view-aware local cross-attention on frozen ViT patch features of a sketch. Not a completion task; observed part not kept exact.
- ShapeNetV1, 5 categories, one model per category.

For our design

The cleanest example of the latent-free pattern we want: dense low-res occupancy first, then values only on the occupied sparse cells. A completion version would swap the sketch condition for a partial TSDF.

How much was read

Full TeX.
