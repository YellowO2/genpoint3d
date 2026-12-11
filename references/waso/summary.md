# WASO

Source: arXiv 2612.12897 (What Does It Cost to Go Online? Depth-Scale Consistency in Causal 3D Point Tracking), project page letchke.github.io/waso

What it does

Training-free. Lifts an online 2D tracker (TAPNext++-512 or Track-On-R) with a per-frame depth model (MoGe-3) and fixes the per-frame depth scale by registering anchor points to a static map (PnP with RANSAC, median log-ratio). Finds that the lifted error is dominated by depth scale drifting over the clip.

Key numbers (Table tab:tapvid3d, standard protocol, minival / full split, AJ / APD)

- WASO, TAPNext++-512 + MoGe-3: average 22.3 / 23.2 AJ, 31.8 / 33.0 APD, OA 84.4 / 85.6; ADT 29.5 / 29.9 AJ, 39.4 / 40.0 APD; DriveTrack 20.1 / 21.3, 28.9 / 30.4; PStudio 17.3 / 18.5, 27.2 / 28.7.
- The same table is the widest published-numbers table found (rows "as reported in the cited papers"). Full split: SpatialTrackerV2 21.4 AJ, 31.0 APD (ADT 24.6, 34.7); TAPIP3D-world + MegaSaM 18.8, 27.4 (ADT 23.5, 32.8); FST 19.0, 28.9; DELTA + UniDepth 13.1, 20.6; DELTAv2 + UniDepth 13.4, 21.0; L4P 12.0, 19.0; BootsTAPIR + ZoeDepth 8.8, 14.8. Minival: ARROW 24.8, 34.1 (ADT 36.0, 47.3); TrackEverything + VGGT-Omega 21.9, 31.2 (ADT 29.1, 40.0; only frames from the query frame on are scored).
- Averaged over trackers and depth models WASO recovers 57% of the gap to an oracle per-frame scale (Section 5, ablation).

Protocol (Section 5): official TAPVid-3D, 256 x 256, "a single per-clip median scale factor", so scale drift stays penalised. Visible points only. Also a new online protocol (query at first visible frame, one causal pass).

For our design

Depth scale drift per frame is the main error of a lifted tracker, which fits our own finding that TAPIP3D suffers on noisy depth. A strong, cheap baseline to rerun: 2D tracker plus depth plus one scale per frame.

How much was read

tapvid3d.tex (the table), the abstract, grep of 5_experiments.tex for protocol lines (11 Dec 2026). Code release not checked.
