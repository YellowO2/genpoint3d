# ARROW

Source: arXiv 2610.01314 (ARROW: Arbitrary Reconstruction and Tracking of 4D Observations in the Wild, RWTH Aachen), page vision.rwth-aachen.de/arrow

What it does

Feed-forward model for 3D reconstruction and 3D point tracking from arbitrary image sets, order-invariant queries against the whole encoded sequence (D4RT style), trained on DA3-Giant for 200k steps.

Key numbers (Table tab:tapvid3d-paper-ready, TAPVid-3D minival, no ground-truth intrinsics, camera coordinates, median scale per sequence; baselines copied from D4RT)

- ARROW: average AJ 24.8, APD 34.1, OA 86.3; ADT 36.0, 47.3, 90.2; DriveTrack 24.1, 35.0, 81.6; PStudio 14.1, 20.1, 87.0.
- D4RT: average 21.2, 28.3, 89.9; ADT 24.0, 31.9, 92.6; DriveTrack 25.7, 34.5, 87.5; PStudio 13.8, 18.6, 89.7.
- SpatialTrackerV2 there: average 14.0, 19.8; ADT 26.0, 34.2. CoTracker3 + VGGT: 10.2, 15.0.
- Also WorldTrack (64-frame clips, first-frame queries, first-camera frame, global median scale): best APD on all four sets (Table tab:worldtrack-paper-ready, numbers not copied).

Quote: "Code and weights are publicly available." (abstract)

For our design

The best minival number found with no ground-truth intrinsics; a query-decoder model on a pretrained geometry backbone, like Aion. Visible points only.

How much was read

tab/tapvid3d.tex, the abstract, Section 4 lines on protocol (11 Dec 2026). The release was not opened.
