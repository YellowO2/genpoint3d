# JoVox

Source: arXiv 2611.10690 (KAUST), Dec 2026. A GitHub repo yuyujunjun/JoVox exists but I did not check that it is the authors' or has weights.

What it does

Latent-free voxel generation. A 64^3 surface occupancy is a hierarchy of 4 levels; a transformer on only the occupied cells (579 tokens on average) predicts the 8-bit occupancy codes of children two levels finer at once. Discrete masked flow matching learns the joint distribution of all levels, so coarse cells are decided with fine cells already present and can be remasked. Image or unconditional.

Key numbers

- Parameters 1.54B (30 blocks, width 1536), frozen DINOv3 ViT-L condition (supplement). Not small.
- 80 sampling steps; voxels in about 1.6 to 2.0 s per shape at batch 8 to 128 on an A100 (table infer-time). 0.82 vs 12.2 TFLOPs per pass against TRELLIS.2.
- Training 4 H100, batch 256, about 2.5 days; 174,528 TRELLIS-500K assets.
- Image to voxels on Toys4k (tab:image): CD_V 0.01107, IoU 0.4158 vs TRELLIS.2 0.01250, 0.4017.
- Unconditional ShapeNet, four categories (tab:shapenet): 1-NNA 0.574, COV 0.501, FID_V 2.06 vs OctFusion 0.805 (32^3 output), 0.290, 46.2 and LAS-Diffusion 0.782, 0.365, 63.3.
- Two-level prediction and joint modeling (tab:ablation-design): CD_V 0.02150 single-level, 0.01941 two-level, 0.01506 joint.

For our design

The strongest 2026 explicit-grid result but a big transformer. Occupancy only, no completion; the remask-after-finer-cells idea would need a mask on observed cells to use for completion.

How much was read

TeX: abstract, experiments, supplement implementation and timing. Method skimmed.
