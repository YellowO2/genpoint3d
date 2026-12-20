# SC-Diff

Source: arXiv 2403.12470, "SC-Diff: 3D Shape Completion with Latent Diffusion Models". No public code or weights found (GitHub search empty; the paper says DiffComplete weights are not open).

What it does

DiffComplete's control branch moved into a latent space. A VQ-VAE (codebook 16,384, latent 16^3 x 3 for a 64^3 TSDF, trained with 3D and rendered depth and normal losses) feeds a time-conditioned 3D U-Net with cross-attention on CLIP features of an RGB view and a ControlNet-style branch on the partial TSDF. So it has a small spatial latent, not a global one. Parameter count not given.

Key numbers

- 3D-EPN l1 average (table 3depn_results): DiffComplete 0.053 at 32^3; ours class-agnostic 0.055 (32^3), 0.058 (64^3), class-specific 64^3 0.047.
- Conditioning (table ablations_conditioning): image only 0.341, partial TSDF only 0.072, both 0.058.
- PatchComplete unseen classes CD/IoU (patchcomplete_results): synthetic 4.08/68.2 vs DiffComplete 4.10/67.5; ScanNet 7.04/51.9 vs 7.18/51.3.
- Versus SDFusion and ShapeFormer (tab:sdfusion): l1 0.068, CD 0.025, IoU 0.55 vs 0.086, 0.058, 0.38.
- VQ-VAE 2D losses cut l1 reconstruction error by 54 percent (ablations_vqvae_2d).
- 100 DDIM steps, about 15 s per sample on an A40; VAE 48 h plus diffusion 120 h on one A40, batch 8.
- Observed part not kept exact.

For our design

Shows the latent gives only a small gain over DiffComplete at 32^3 (0.055 vs 0.053), and the gain is mostly 64^3 and the RGB image. Our case (grid already small) does not need the VQ-VAE.

How much was read

TeX: method, experiments, supplement tables.
