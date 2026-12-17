# SpatialTrackerV2

Source: arXiv 2507.12462, code henry123-boy/SpaTrackerV2

What it does

Tracks and estimates depth in one model. Best on TAPVid-3D when it came out (July 2025), passed since.

Details, copied from the old README

| SpatialTrackerV2 | arXiv 2507.12462 | `henry123-boy/SpaTrackerV2` | Current best on TAPVid-3D. Tracks and estimates depth in one model. |

SpatialTrackerV2 (`spatialtrackerv2/repo`, `models/SpaTrackV2/models/tracker3D/TrackRefiner.py`)
- Each refinement round carries, besides the tracks: visibility, a confidence and a dynamic probability per point (static or moving), each fed back and corrected; a depth scale and shift per frame and a dense depth residual (depth is refined, not given).
- Each round fits the camera to the points it believes static, weighted by the dynamic probability and confidence (`cam_from_track`): a rigid fit inside the loop.
- Per-point tokens are rebuilt each round from the carried state; a few global tokens are carried round to round.


- SpatialTrackerV2 (Tables 2, 3, aligned by scale and shift, so not metric): Bonn AbsRel 0.028 vs MegaSaM 0.037; Sintel 0.199 vs 0.185; TUM-dynamic ATE 0.012 vs 0.013 m. About 5 to 10 s per 100 frames; MegaSaM 5 to 10 min.

TAPVid-3D (Table tab:3d_tracking_tapvid, from the TeX, 11 Dec 2026), full benchmark, AJ / APD3D / OA: SpatialTrackerV2 with its own depth and camera: Aria 24.6 / 34.7 / 93.6, DriveTrack 17.6 / 26.1 / 90.8, PStudio 21.9 / 32.1 / 87.4, average 21.2 / 31.0 / 90.6; with MegaSaM 19.8 / 29.1 / 90.0; TAPIP3D + MegaSaM 18.8 / 27.4 / 86.4; CoTracker3 + MegaSaM 17.3 / 25.9 / 87.8; DELTA + UniDepthV2 13.1 / 20.6 / 83.0. No longer the best: see the comparison in searches.md, "Search: who is best at 3D point tracking on real video" (11 Dec 2026).

For our design

Closest tracker to our correction loop: it fits the camera to believed-static points inside the loop and carries a dynamic probability per point.

How much was read

Code read: spatialtrackerv2/repo, models/SpaTrackV2/models/tracker3D/TrackRefiner.py. Tables 2, 3 via an HTML read (5 Dec 2026).

Query head (18 Dec 2026)

Not a light one-pass head. The back end (SyncFormer) is an iterative transformer on the whole track set with 2D correlation (CoTracker3 style) and 3D correlation on normalized point maps, local patch radius 3 at scales 1 to 4, time embedding and camera-projected global-position embedding. It outputs 2D tracks, 3D tracks, dynamic probability and visibility per iteration, then a bundle-adjustment step.
- "correlation embeddings are first encoded into a compact set of 2D and 3D proxy tokens using cross-attention" (sec 3, SyncFormer)
Iteration count, speed and head ablations were not read (only sec 3 text).
