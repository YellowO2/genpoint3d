# Latent Uncertainty-Aware Multi-View SDF Scan Completion (Zakeri, Ruppert, Braun, Lensch, WACV 2026)

No arXiv version. Read from the CVF PDF (source/paper.txt): method, tables 1 and 2, limits. Appendix not read.

## What it does

Completes one object from one or many partial depth scans. Each view's partial mesh gives an SDF plus an uncertainty grid (128^3). Views are fused by inverse-uncertainty weighting, with a prior that says unseen space is slightly outside (s0 = -0.03, u0 = 1). The fused SDF is split into 64 patches of 32^3, each encoded by a convolutional patch VAE (P-VAE, pre-trained on ShapeNet, latent 4096 per patch, no quantisation). A transformer maps the 64 latent tokens to completed latent tokens. Deterministic, one forward pass, no diffusion. Marching cubes at the end. An optional Eikonal seam-removal CNN fixes patch borders.

## Facts asked for

- Representation: dense 128^3 SDF, patch latents (64 x 4096), no vecset.
- Network: standard PyTorch transformer encoder, 18 layers, width 2048, 16 heads. Parameter count not stated (roughly 900M by layer count, our estimate). Uncertainty is encoded by a 2-block 3D CNN trained jointly.
- Conditioning: concatenation of SDF latent tokens, uncertainty tokens and 3D positional encoding per patch, then a linear layer to 2048. No cross-attention, no mask.
- Sampling: one forward pass. Time not reported in the part read.
- Seen part kept exact: no. Output is the transformer's prediction decoded by the P-VAE; seam removal makes it worse on metrics.
- Training data: all of Objaverse 1.0. Depth rasterised with nvdiffrast on the GPU per sample, 20 Fibonacci camera views, random, continuous or stratified view choice, 1-20 views for 10 epochs then 1-4 views for 4 epochs. Ground truth is the SDF fused from 100 views. L1 loss in latent space. About 8 TiB of cached data.
- Needs no camera pose: uncertainty comes from the partial mesh.

## Numbers

Table 1, Objaverse 1.0, IoU / F1 / CD-L2:
- Ours 1 view 0.524 / 0.506 / 4.415. PatchComplete zero-shot 0.413 / 0.239 / 5.968.
- Ours 2 views 0.601 / 0.589 / 4.107. 3 views 0.636 / 0.625 / 3.882. 4 views 0.653 / 0.644 / 3.915.
- Without uncertainty, 1 view: 0.413 / 0.364 / 6.574. So uncertainty is worth about 0.11 IoU.
- Fused SDF alone, 1 view: IoU 0.138.
- Seam removal lowers all numbers (1 view IoU 0.515, CD-L2 5.493).

Table 2, ShapeNet unseen categories, IoU / CD-L1: Ours 0.684 / 3.04, DiffComplete 0.675 / 4.10, PatchComplete 0.654 / 4.27, zero-shot (trained on Objaverse) 0.637 / 3.23.

## Code and weights

github cgtuebingen/ua3dscancomp (GPL-3.0), cloned to repo/. Weights on Hugging Face zakeri68/3D-scancomp-objaverse, test LMDB also on HF. The on-the-fly SDF data code is not yet published.

## For the design

- Closest to our setting (Objaverse, rendered depth, many views fused). Shows that an explicit per-voxel uncertainty (observed, free, unobserved) is a strong input: 0.11 IoU.
- It is a regressor, so it gives the mean shape in unseen parts; no samples.
- Large (18 x 2048) and 128^3, so not small or fast by our bar.
- Does not keep the seen part exact.
