# TrackEverything

Source: arXiv 2609.30222 (TrackEverything: Long Horizon Dense Tracking via De-Duplicating 3D Scene Representations)

What it does

Dense all-frame 3D tracker for long video: sliding windows, voxel de-duplication of tracks at window borders, a static/dynamic split, 3D feature sampling by projecting candidates into the frames. 61M parameters, trained on Kubric, PointOdyssey, Dynamic Replica. Takes outside geometry.

Key numbers (Table tab:tapvid3d_full, TAPVid-3D minival, VGGT-Omega geometry; APD-P is the official depth-scaled thresholds, APD-M fixed 0.1 to 1.0 m)

- First 48 frames, APD-P ADT / DriveTrack / PStudio / average: TrackEverything 45.7 / 28.2 / 30.1 / 34.7; TAPIP3D 45.6 / 26.7 / 30.0 / 34.1; DELTAv2 44.3 / 28.4 / 30.4 / 34.4; CoTracker3 43.1 / 29.7 / 29.6 / 34.1; SpatialTrackerV2 with VGGT-Omega 43.8 / 29.4 / 24.9 / 32.7, native 37.7 / 28.6 / 25.1 / 30.5; D4RT (closed, its own numbers) 40.8 / 41.0 / 49.6 / 43.8.
- Full length: TrackEverything 40.0 / 26.5 / 27.2 / 31.2; TAPIP3D 37.2 / 24.5 / 27.6 / 29.8; DELTAv2 34.7 / 27.3 / 27.7 / 29.9; CoTracker3 34.5 / 27.4 / 27.1 / 29.7; SpatialTrackerV2 with VGGT-Omega 36.6 / 28.1 / 23.7 / 29.5.
- With sensor geometry: ADT 46.5, PStudio 71.7 (Section 4, ablation text).

Quote: "Reproducing sparse baselines on TAPVid-3D has proven difficult due to the lack of standardized evaluation code." (supplement, Fair comparisons)

For our design

With the same VGGT-Omega geometry every tracker lands within about 2 APD of the others: the geometry, not the tracker, sets the number. Source of the APD-P and APD-M names.

How much was read

tables/tapvid3d_v2_sections.tex, Section 4 protocol paragraphs, supplement Fair comparisons (11 Dec 2026). AJ and OA are in a supplement table not read. Alignment not found by grep. Code: "with our codebase" is promised, not checked.
