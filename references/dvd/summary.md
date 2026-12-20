# DVD (Discrete Voxel Diffusion)

Source: arXiv 2605.07971 (NeurIPS 2026 template). Code github TeCai/DVD and Hugging Face Zhengrui/dvd weights exist (README links, not run).

What it does

Discrete diffusion on the sparse voxel occupancy used as the first stage of TRELLIS-style SLat pipelines. Categorical occupancy, no thresholding. Inpainting and editing in one pass after fine-tuning with block-structured noise (BSP), so a kept half stays clean.

Key numbers

- About 550M parameters for the TRELLIS checkpoints it compares to, 400K steps, batch 256 (experiments).
- Image-conditioned inpainting with a masked half-space, NFE 128 (Section inpaint): beats continuous TRELLIS; exact figures not read.
- JoVox reports DVD worse than TRELLIS on Toys4k voxels (CD_V 0.01973 vs 0.01328).

For our design

Shows the training recipe for exact-keep inpainting in a voxel diffusion (mask patterns at training that match the test). Large model.

How much was read

TeX: abstract and grep of method and experiments only.
