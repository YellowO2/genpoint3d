# Complete3D

Source: arXiv 2612.03578 (Dec 2026), TeX in source/. GitHub Ziruiwang409/Complete3D (MIT): inference code and weights out (HF wwwwzr409/complete3d); training code not seen.

What it does

Scene completion on GenRecon (TRELLIS.2 scene model), LoRA rank 8 plus additive conditioning.

How the observation conditions it

- Per-cell channels: surface occupancy, observed free space, a reliability channel.
- Losses that keep the observation are applied in decoded space; unknown regions are not penalised.
- A teacher-student step adapts it to real captures.

Cost: 20k + 20k + 10k steps, batch 16 on 4 GPUs. 12 steps, about 3 min per scene.

Numbers: ScanNet++ CD on unobserved parts 0.0831 (best variant) against GenRecon 0.1070.
