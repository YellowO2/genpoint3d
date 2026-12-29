# L2D2-GS (2606.29374, Jun 2026)

What it does: a driving scene as Gaussians. 12 learnt update steps on a coarse set of 800K, one adding step, 24 more steps.

- Adding: a policy picks 400K out of 4M candidates (from LiDAR and MapAnything).
- Teaching the adding: rebuild with and without, and give each added piece its share of the drop in picture error, less a penalty where depth disagrees. The updater is taught first, then the policy, then both.
- PandaSet, 80 frames, PSNR: 24.19 with 1.2M, 98 s; G3R 23.18 with 3M; fitting per scene 24.57 in 70 to 80 min.
- The same number placed at the start instead: 23.78. One shared network for all steps: 23.18, separate ones better.
- Stop: fixed budget.

Broke or missing: needs LiDAR and true tracks; Gaussians, not solid shapes. No code found.

For us: the only one that learns where to add from the picture error alone, with no true shapes.

Read: main text.
