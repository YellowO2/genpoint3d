# RoboWorld4D

Source: arXiv 2612.23210 (TUM, 14 Dec 2026). cnlintum/RoboWorld4D is the project page only.

What it does

A 4D world model for robot policies: 4 past frames, actions and an instruction are encoded once (frozen ViT-Tiny distilled from DINOv3); each query pixel and target time is decoded alone (10-layer cross-attention decoder) into a 3D position, its log variance, visibility and a rigid embedding. Rigid Motion Coupling (RMC): affinity between queries 2 sigmoid(-|e_q - e_p|^2) as in RAFT-3D, times precision from the predicted variances (stop gradient); each query fits a weighted Kabsch over its neighbours from now to tau, and a learned gate (initialised at 0) mixes the rigid position into the raw one. Loss: Gaussian NLL on the refined position, visibility BCE, and training-only residuals (acceleration, gripper penetration) as virtual zero observations.

Key numbers

- RMC ablation, retrained from scratch (4_experiments.tex, tab:scratch_ablations): removing RMC raises forecast error 23.1% on average over six suites, the largest of the terms.
- In the final model, removing RMC leaves per-point error within 1 mm but nearly doubles the rigidity error within a body, 5.6 to 10.0 mm on StackCube; the learned gate settles at 0.72.
- LIBERO 96.1%, ManiSkill3 87.2% success; 16.8 ms per forecast for 366 queries.

Quotes

- "learns which points move together without object masks" (Sec. 5)

For our design

- A learned, mask-free soft grouping plus weighted Kabsch per query, trained end to end through the fit, with a zero-initialised gate: the standard form (RAFT-3D lineage) if we ever drop masks for points.
- Its finding matches TrackOpt's: the rigid fit fixes coherence more than per-point error.
- Robot scenes, fixed camera, short horizon; no shape, no object list.

Read: method, experiments (coherence, ablations). Not read: supplement.
