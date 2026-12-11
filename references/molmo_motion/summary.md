# MolmoMotion

Source: arXiv 2606.18558, code allenai/molmo-motion

What it does

3D trajectory forecasting in a metric world frame, from a text instruction, 3 history frames and 8 points a call.

Details, copied from the old README

- MolmoMotion (arXiv 2606.18558, `allenai/molmo-motion`): 3D trajectories in a metric world frame, from a text instruction, 3 history frames and 8 points a call; 4B parameters. PointMotionBench, 2 s at 15 fps: HOT3D ADE 0.109 m, WorldTrack 0.143 m. Running it on our clips stopped on a PyTorch build newer than NSCC's driver. Two heads compared (Sec. 2.2, 4.1, Table 1, best-of-5): autoregressive text tokens (mm bins, cross-entropy) beat flow matching (DiT, 10 Euler steps) on every ADE, FDE and PWT cell, e.g. HOT3D (3) ADE 0.109 vs 0.135 m, WorldTrack (3) 0.143 vs 0.158; authors: "likely because conditioning on the previously generated coordinate sequence encourages temporally smooth predictions". Read from the arXiv HTML v2 (appendix D.4, E not read).

For our design

Not yet judged against docs/design.md. Running it on our clips stopped on the PyTorch build (see the text).

How much was read

Arxiv HTML v2 read; appendix D.4 and E not read (checked 24 Oct 2026).
