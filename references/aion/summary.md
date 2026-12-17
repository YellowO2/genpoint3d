# Aion

Source: arXiv 2612.15409 (9 Dec 2026), page aion-4d.github.io

What it does

Encodes timestamped RGB frames once into a global continuous-time 4D scene and decodes independent queries at real-valued times (between and beyond frames): reconstruction, 3D tracking and forecasting in one model, a full fine-tune of VGGT-Omega.

Key numbers (Table tab:tracking, TAPVid-3D, full-length videos, RGB only, no ground-truth intrinsics, official code; "Aligned" is the official global median scale, "Metric" no alignment)

- Aion aligned, AJ / APD / OA: ADT 42.3 / 52.8 / 87.4; DriveTrack 20.9 / 28.8 / 86.5; PStudio 15.7 / 22.5 / 85.6. No average in the table.
- Aion metric: ADT 45.1 / 57.1; DriveTrack 11.5 / 17.2; PStudio 5.9 / 9.0.
- Baselines aligned, ADT AJ / APD: CoTracker3 + VGGT-Omega 28.6 / 38.9; TrackEverything + VGGT-Omega 26.4 / 35.8; SpatialTrackerV2 23.4 / 34.9; CoTracker3 + DA3 22.8 / 31.5; 4RC 18.0 / 24.7; Point4D 13.7 / 24.1. D4RT as its authors report, first 48 frames: 24.0 / 31.9.
- Its baselines sit far below the same methods in SparTrack3D's table (TrackEverything + VGGT-Omega on ADT APD 35.8 against 48.3; on PStudio 3.4 against 29.1), so the two tables are not one ranking.
- Long video, PointOdyssey test, moving points (Table tab:long_horizon_tracking): Aion AJ 5.8, APD 12.0; CoTracker3 + VGGT-Omega 5.1, 9.6.
- Forecasting: TAPVid-3D-Future, made from minival, 1.5 s history and 1.5 s future, ADE and FDE in cm (Section supp_tapvid3d_future); "On ADT, holding points static is the strongest baseline."

For our design

Closest rival in one model. Visible points only on TAPVid-3D. Its forecasting test on TAPVid-3D minival is a ready comparison for our future frames.

How much was read

tables/tracking.tex, long_horizon_tracking.tex, the TAPVid-3D paragraphs of Section 4 and the supplement (11 Dec 2026). Which split (minival or full) is not said in what was read. No code link found in the TeX.

Query head (18 Dec 2026)

(a) Query q = (u, v, t_src, t_tgt) with real-valued time; token = Fourier(u,v) + sinusoidal t_src and t_tgt + a 9x9 RGB patch only when t_src is an input frame (else a learned null embedding).
- "The token combines Fourier features of (u,v), sinusoidal encodings of t_src and t_tgt, and ... a local RGB patch" (sec 3, decoder)
(b) Head: 8 cross-attention blocks, width 1024, 16 heads, FFN ratio 4, reading only the concatenated final frame- and global-attention outputs of the encoder (VGGT-Omega init). Half the heads use RoPE in (t_src, u, v), half in t_tgt only; one pass.
(c) Outputs via light MLP heads on the decoded token: relative-scale XYZ, image projection, visibility, future displacement, and a relative-pose head between query times.
(d) Cost: no per-query speed or head parameter count found in the files read.
(e) Ablation (tab:architecture_ablation, reduced recipe, 3D-AJ aligned / AbsRel aligned): no RoPE 17.8 / .129; (u,v) RoPE 19.9 / .085; t RoPE 18.5 / .096; both 20.0 / .077. The relative-pose head is said to help tracking (sec 3). No local-patch or layer-count ablation found.
