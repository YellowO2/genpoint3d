# TrackOpt

Source: arXiv 2612.04828 (KAIST, 3 Dec 2026). cvlab-kaist/TrackOpt holds only the project page; code "upon acceptance".

What it does

Post-hoc, per-scene refinement of any 3D tracker's output: fuse several depth guesses, group tracks by SAM3 video masks, fit one rigid tubelet per group (per-frame rigid fit, RANSAC, then a B-spline), pin static groups in a world frame, then fix each group's depth along the camera axis from its 2D size change.

Key numbers

- TAPVid-3D minival, median scale, true intrinsics (tab/tab_tapvid_depthsplit.tex): TAPIP3D 18.4 / 26.8 average AJ / APD; with their depth and cameras 24.0 / 33.9; plus refinement 26.1 / 36.4. ADT: 24.4 / 33.8, then 33.2 / 44.2, then 33.5 / 44.5. Best gain from refinement is DELTAv2, APD +6.5 average.
- Static against moving points, ADT 39 clips, APD (tab/table_static_dynamic.tex): TAPIP3D 34.9 / 11.4; with their depth and cameras 46.9 / 17.3; plus refinement 46.5 / 17.7. SpatialTrackerV2 33.2 / 16.1. HOT3D 49 clips: TAPIP3D plus all 54.6 / 27.8.

For our design

- On real ADT, moving points score about a third of static ones for every tracker; rigid group fitting adds only 0.4 on moving points. Most of the gain is better depth and camera.
- Our moving-seen and moving-hidden rows are where the room is; their ADT moving-point numbers are a direct reference for ours.

Read: method, main and static-moving tables, HOT3D table. Not read: supplement in full.
