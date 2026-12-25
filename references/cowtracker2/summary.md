# CoWTracker2 (arXiv 2612.37752, 23 Dec 2026, Oxford and Meta)

Sparse 2D point tracker by warping features instead of correlation, on VGGT-Omega's tokens. One extra linear layer says for each point and frame whether it has moved in the world since the query frame, not only in the picture. Lifted to 3D with another model's depth.

Key numbers

- TAPVid-3D minival, first 48 frames (tab:tapvid3d), APD on ADT and on average: CoWTracker2 with VGGT-Omega depth 45.8 and 37.7; Pi4 alone 44.5 and 34.7; TrackEverything with VGGT-Omega 45.7 and 34.7; CoWTracker2 with ARROW's geometry 45.0 and 40.6.
- The same tracks with true depth: ADT 83.3, average 80.9. So true depth is worth about 37 APD on ADT, while the leading trackers there are within about 2 of each other.
- Camera from its tracks (tab:abl:ba), AUC@3: all tracks 77.6, only those it calls static 86.8.
- The motion state is taught on Kubric alone: moved more than 0.01 scene units since the query frame (Dynamic point head).

For us

- On ADT the limit is the depth, not the tracking. The table does not split moving from static points.
- Its moving flag per point is a ready signal for which things move, with no flow or masks. A possible vote for joining torn pieces, or a check on Find. Not tested by us.

Release: inference code and weights (facebookresearch/cowtracker2, 3.9 GB), FAIR Noncommercial Research License; about 20 GB of GPU memory for 100 frames, so not on the laptop as is.

How much was read: the dynamic head part of the method, the 3D and ablation tables, part of the README.
