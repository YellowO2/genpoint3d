# Channel Match

Source: arXiv 2610.15321 (Oct 2026), TeX in source/.

What it does

Few-step distillation of the TRELLIS.2-4B shape flow at 1024³: continuous self-consistency, student initialised from TRELLIS.2, up to 80k steps.

Numbers

- tab:speed (A800): shape sampling 5.29 s to 1.18 s; end to end 11.51 s to 7.55 s.
- tab:main, Toys4K FD-DINOv2: teacher 12 steps 106.66, teacher 2 steps 155.40, ours 2 steps 127.44, ours 4 steps 113.56, MDT-dist 2 steps 132.80.
- Few-step shape latents drift per channel and break the frozen texture flow; a training-free per-channel calibration fixes it.
