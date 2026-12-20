# LT3SD

Source: arXiv 2409.08215, CVPR 2025. Code out (github quan-meng/lt3sd, released 2025-05, checkpoint on OneDrive).

What it does

Large 3D scene generation, patch by patch and coarse to fine. A scene becomes a latent tree: at each level a TUDF grid (low frequency) plus a latent feature grid (high frequency). A 3D U-Net diffusion model predicts the latent patches. Unconditional generation, with patch-wise inpainting used to extend scenes. No shape completion benchmark.

Key numbers

- Unconditional 3D-FRONT (tab:quanComparison): 17.6-8.8-2.2 cm levels give COV-CD 53.10, 1-NNA-CD 53.22, FID 13.39; XCube FID 55.35, 1-NNA-CD 56.45.
- Latent tree vs cascaded latents (tab:ablation): same 13.3M parameters, 0.87x training, 0.80x storage, recon l2 3.20e-4 vs 4.91e-4.
- DDIM sampling; time per scene not read.

For our design

Not an object completer. Relevant idea: TUDF at each level carries the low frequencies so the latent only holds detail, and patch inpainting extends a grid.

How much was read

TeX: method overview, tab/comparison and ablation, supplement mentions. Not read: sampling time, network sizes.
