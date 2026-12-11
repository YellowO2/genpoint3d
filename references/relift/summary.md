# ReLift

Source: arXiv 2610.42136 (ReLift: Dense 3D Tracking as Lifted Trajectory Repair), page relift3d.github.io

What it does

One trained corrector that repairs the 3D lift of a dense 2D tracker (AllTracker, CoWTracker) on any geometry provider (DA3, VGGT-Omega, 4RC).

Key numbers (WorldTrack: ADT, PStudio, PointOdyssey, Dynamic Replica; first 84 frames, points visible in the reference frame; APD3D, all / dynamic points)

- RANSAC Sim(3) alignment (Table tab:main_apd), ADT all / dyn: CoWTracker + VGGT-Omega 94.14 / 92.09; TrackCraft3R + VGGT-Omega 92.56 / 89.54; V-DPM 88.42 / 79.40; 4RC 87.07 / 78.57; DELTAv2 + VGGT-Omega 84.57 / 91.67. Mean over four sets: CoWTracker + 4RC 89.01 / 86.95.
- Scale only (Table tab:main_apd_global), ADT all / dyn: CoWTracker + VGGT-Omega 92.32 / 88.82; 4RC 83.09 / 68.24; V-DPM 84.41 / 69.61. PStudio falls from 92.20 to 72.49 for the same method.
- AJ under Sim(3) (Table tab:app_ajoa): ADT 90.54, mean 76.14 at best.
- An occluded subset is scored too (Section 4: ground-truth-occluded point-frames from All, with the All alignment); numbers not copied.

For our design

Sim(3) against scale-only moves the same method by up to 20 APD, and WorldTrack numbers (80 to 94) are a different scale from the official TAPVid-3D ones (30 to 50): never mix them.

How much was read

The three APD and AJ tables, the baseline-settings table, grep of Section 4 (11 Dec 2026). Code: the abstract says the project page has it, not opened.
