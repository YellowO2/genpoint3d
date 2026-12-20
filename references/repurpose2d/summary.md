# Repurposing 2D Diffusion Models for 3D Shape Completion (arXiv 2512.13991, CVPR 2026 template)

Read from the TeX in source/: abstract, method, experiment setup, tables for Objaverse and for 1 to 3 views, supplement implementation. No title line in the source folder was checked against the arXiv page.

## What it does

Turns the partial point cloud into a Shape Atlas: a 128x128 image with 8 channels (xyz, normal, visibility mask, dummy), made by spherical then planar offsetting with optimal transport matching (N = 16384 points). A Stable Diffusion v1.5 U-Net, fine-tuned without the VAE, denoises the atlas of the complete shape. A second U-Net (initialised the same, trained first with the denoiser frozen) encodes the incomplete atlas and conditions it. The atlas is mapped back to a point cloud.

## Facts asked for

- Representation: point cloud as 2D atlas, no grid, no SDF, no latent (diffusion in atlas space).
- Network: two SD 1.5 U-Nets (about 860M each, our count from the base model; the paper gives none).
- Conditioning: the incomplete atlas goes through the conditioning U-Net (ControlNet-like features); the visibility mask is a channel.
- Seen part kept exact: not stated in what was read. The input atlas has the same format as the output, so copying the seen points back is possible but was not claimed.
- Sampling: v-prediction objective; the number of steps and the time per shape were not found. Making one atlas takes under 30 s for 16384 points (supplement), which is a CPU optimal-transport step and would cost at test time.
- Training data: ShapeNet-55 and Objaverse (objects with at least 1600 faces), 16 camera views per object at 512x512, 120 degree field of view, depth back-projected into point clouds. Curriculum 100K + 100K + 100K steps.
- Code and weights: not found in the TeX.

## Numbers

- ShapeNet-55 by view count, CD-avg (L2 x1000) / F1: 1 view 1.13 / 0.443, 2 views 1.22 / 0.445, 3 views 1.05 / 0.442. PoinTr 10.05 / 0.455 for 1 view. So F1 is slightly below PoinTr and CD is far better; the CD gap of ten times looks like a different CD protocol, so read it with caution.
- Objaverse test (table objaverse): CD-avg 1.69, F1 0.472, against PoinTr 79.04, 0.387. Only PoinTr compared.

## For the design

- Shows a pretrained image diffusion model can be reused for completion with a mask channel, but it is two SD-size networks and a slow atlas preprocessing step, so it is not small or fast.
- Weak comparison set (PoinTr-era baselines), F1 not above PoinTr on ShapeNet. Low priority.
