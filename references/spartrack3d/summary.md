# SparTrack3D

Source: arXiv 2612.01257, 1 Dec 2026

What it does

A tracker scored on hidden points too: the same APD on the point-frames the truth calls hidden. VGGT-Omega depth and cameras for every method, world coordinates, a per-point dynamic probability, no bodies, no physics.

Details, copied from the old README

SparTrack3D (arXiv 2612.01257, 1 Dec 2026, Tables 1, 2, 8, read): scores hidden points as the same APD on the point-frames the truth calls hidden. Full length, VGGT-Omega depth, APD seen / hidden: ADT 51.9 / 28.6, DriveTrack 30.9 / 21.2, PStudio 31.5 / 19.9; TAPIP3D 48.5 / 21.9, 29.4 / 17.8, 30.4 / 15.6. A moving object fully hidden in 5.7% of frames on ADT, 1.7% on DriveTrack, 0.5% on PStudio; 32.4% of point-frames on its own BEHAVIOR-1K container set (140 videos, release not stated). Long hiding is tested only on synthetic data.

SparTrack3D hidden APD, code and depth handling (checked 6 Dec 2026): no code is out. Its project page (mingqij.github.io/spartrack3d) says "Code (Coming Soon)" with a link to #, and the supplement says "We plan to release the model". Read in the arXiv HTML through a summariser: Section 4.1 and Appendix D (first 100,000 of 103,336 characters). Section 4.1: APD_occ-P computes APD-P "on the ground-truth-occluded point-frames, with the same thresholds as on visible frames"; thresholds are "pixel thresholds {1,2,4,8,16} unprojected at the depth of each point"; predictions are "first aligned to the ground truth by a median scale". Nothing on near-zero depth, points behind the camera, a depth floor, a mask or clipping, so the paper does not say. Official TAPVid-3D code (google-deepmind/tapnet, tapnet/tapvid3d/evaluation/metrics.py, read lines 20-32, 190-215, 262-292) has no floor and no depth mask on the tolerance: `return gt_tracks[..., -1] / mean_focal_length[..., np.newaxis, np.newaxis]` (lines 23-28), then `pointwise_thresh = thresh * multiplier` and `np.sum(np.square(pred_tracks - gt_tracks), axis=-1) < np.square(pointwise_thresh)` (lines 274-278). So a ground-truth z of 0 gives zero tolerance, and a negative z gives a positive tolerance because it is squared. The only guards are `np.maximum(took, 1e-12)` on the query-frame depth used for scaling (line 211) and 1e-12 on the norms (lines 199-201). The metric counts only `visible` points, so for hidden frames SparTrack3D must have changed that mask.

- SparTrack3D (arXiv 2612.01257): VGGT-Omega depth and cameras for every method, world coordinates, a per-point dynamic probability, no bodies, no physics. Hidden APD on the full TAPVid-3D: 23.2 (TrackEverything 21.1, TAPIP3D 18.4). It notes most hidden TAPVid-3D points are still or briefly hidden.

- SparTrack3D Table 6: MegaSaM to VGGT-Omega as the geometry raises TAPVid-3D visible AJ-P 19.8 to 28.2, hidden 8.0 to 11.2. Its ADT numbers (APD 51.9 seen) are with VGGT-Omega.

For our design

Our pooled hidden number (Hidden, as SparTrack3D) follows its formula. It does not say how it handles near-zero depth, which is why our variation uses straight-line distance. See docs/design.md and AGENTS.md.

TAPVid-3D tables from the TeX (11 Dec 2026)

Protocol: all 4,419 videos of the full split at full length, official depth-scaled thresholds (named -P after TrackEverything), predictions "first aligned to the ground truth by a median scale" (supplement), VGGT-Omega geometry for every method that takes one.

Visible points (Table tab:tapvid3d), AJ-P / APD-P / OA:

| method | geometry | ADT | DriveTrack | PStudio | average |
| --- | --- | --- | --- | --- | --- |
| SparTrack3D | VGGT-Omega | 41.6 / 51.9 / 93.6 | 21.8 / 30.9 / 87.4 | 21.4 / 31.5 / 89.0 | 28.2 / 38.1 / 90.0 |
| TAPIP3D | VGGT-Omega | 37.2 / 48.5 / 91.6 | 20.5 / 29.4 / 85.1 | 19.6 / 30.4 / 84.2 | 25.8 / 36.1 / 87.0 |
| TrackEverything | VGGT-Omega | 38.2 / 48.3 / 90.0 | 18.3 / 27.3 / 86.1 | 19.6 / 29.1 / 86.6 | 25.4 / 34.9 / 87.6 |
| CoTracker3 | VGGT-Omega | 32.4 / 43.1 / 93.1 | 20.6 / 29.1 / 89.1 | 20.0 / 29.9 / 87.1 | 24.3 / 34.0 / 89.8 |
| DELTAv2 | VGGT-Omega | 30.9 / 40.7 / 88.8 | 21.1 / 30.1 / 87.7 | 19.9 / 30.7 / 82.8 | 23.9 / 33.8 / 86.4 |
| SpatialTrackerV2 | its own | 24.6 / 34.7 / 93.6 | 17.6 / 26.1 / 90.8 | 21.9 / 32.1 / 87.4 | 21.4 / 31.0 / 90.6 |

Hidden points (Table tab:tapvid3d_occ), AJ_occ-P / APD_occ-P, average: SparTrack3D 11.2 / 23.2; TrackEverything 9.6 / 21.1; TAPIP3D 7.3 / 18.4; DELTAv2 5.6 / 15.1. ADT: SparTrack3D 18.2 / 28.6; TrackEverything 15.6 / 25.5; TAPIP3D 13.2 / 21.9.

Geometry (Table tab:geometry, SparTrack3D, full split average): MegaSaM AJ-P 19.8, APD-P 28.7, hidden 8.0 / 17.1; VGGT-Omega 28.2, 38.1, hidden 11.2 / 23.2.

True against estimated geometry, Dynamic Replica (Table tab:dynrep), APD-P: TAPIP3D 72.3 with true geometry, 30.3 with VGGT-Omega; SparTrack3D 80.4 and 30.7. BEHAVIOR-1K (Table tab:b1k): TAPIP3D 55.4 and 24.3.

It says other papers' protocols differ (Section 4.2): D4RT 48-frame clips, TrackEverything minival, Any4D the first 64 frames of 50 videos, ReLift the first 84 frames; "Their numbers are therefore not directly comparable."

How much was read

Tables 1, 2, 8 read (4 Dec 2026). Section 4.1 and Appendix D through a summariser, first 100,000 of 103,336 characters (6 Dec 2026). Table 6 from the depth-and-camera search (5 Dec 2026). No code is out.
