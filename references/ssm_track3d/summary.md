# 3D Point Tracking with State Space Models

Source: arXiv 2609.34035

What it does

Optical flow (SEA-RAFT, WAFT) plus Depth Anything 3 metric depth plus a Mamba refiner, run on a 12 GB laptop GPU. Argues for an absolute metric AJ (no scaling, fixed thresholds 1 cm to 2.56 m) next to the official one.

Key numbers (TAPVid-3D minival, their own pipeline, as fractions)

- Official median-scaled AJ (Table tab:median): DELTA + DA3-l 0.141 mean; their best 0.121 to 0.134; SpatialTrackerV2 0.018; TAPIP3D + MegaSaM 0.002.
- Absolute metric AJ (Table tab:abs): their best 0.256 mean; DELTA + DA3-l 0.183; SpatialTrackerV2 0.126.

For our design

Not a ranking to trust: SpatialTrackerV2 at 1.8 AJ and TAPIP3D at 0.2 here against 21 and 19 in their own papers shows how far a re-run under other conditions can fall. Trains its refiner on the full split and tests on minival.

How much was read

The two DA3-l tables and grep of Section 4 (11 Dec 2026).
