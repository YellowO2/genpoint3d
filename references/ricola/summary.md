# RICOLA

Source: arXiv 2611.37520 (Nov 2026, CVPR 2027 template).

What it does

Self-supervised slot attention with K = 10 slots groups given 3D point trajectories (T x Q x 3, visibility, DINOv3 features at the tracks) into rigid components; one assignment per trajectory for the whole clip. No pose head: SE(3) comes after, by weighted Umeyama per group.

Key numbers

- tab:kubric_main_table, moving-object discovery, 500 Kubric test scenes, true tracks: ARI 0.73, mIoU 0.69, F1 0.72. With MoSE3 tracks 0.46 ARI. SM4RT + HDBSCAN 0.84 ARI, MoSE3 + HDBSCAN 0.39 (as reported by the search agent).
- tab:pose_tracking, HO3D: RRE 41.2, ADD 2.81; true masks 36.99, 2.56.
- Losses: pairwise-distance rigidity, slot redundancy, feature; no labels.

For our design

Shows a fixed slot set over trajectories finds Kubric objects without labels, but needs tracks given and has no pose or objectness head. "we use a fixed number of K slots as an upper bound" (conclusion). Code: "will be released".

How much was read

TeX: intro, supplement settings, conclusion by search; tables through two Sonnet agents (13 Dec 2026).
