# FORGE3D

Source: arXiv 2612.18731 (Dec 2026), TeX in source/. No code found.

What it does

Object shapes from one or more views on SAM 3D Objects, forced to match the observed geometry and appearance.

How the observation conditions it (latent forcing)

- SS flow starts from Enc_ss(partial occupancy) instead of noise.
- SLAT flow starts from encoded DINOv2 features back-projected onto visible voxels, noise elsewhere.
- Nothing is re-imposed during sampling. Both flows are fine-tuned with x0 set to the forced start.
- Plus a geometric bias in cross-attention and a Plücker embedding through a zero-init projection.

Cost: 4 A100, about 4 days (SS 50k steps batch 32, SLAT 60k steps batch 12).

Numbers: Toys4K 4 views CD 0.0080 / F 0.845, against Pixal3D 0.0095 / 0.749 and Amodal3R 0.0221 / 0.407.
