# Pi4

Source: arXiv 2611.23144 (Nov 2026), code and weights out (pi4/repo), CC BY-NC 4.0 for code and weights.

What it does

One feed-forward model, about 0.5B, for depth, camera, metric scale, 2D and 3D point tracks and moving-object masks from any set of images. Shared DINOv3 encoder, two looped decoders (frame and cross-view attention, as VGGT and pi3; weights shared across loop steps, as Deja View). Geometry branch 343M, trained first; then frozen while the motion branch is trained (method, Training Objectives).

How the motion is made (method, sec:method-motion)

- The motion decoder is conditioned on detached geometry features by spatial AdaLN.
- The tracking head is CoWTracker's iterative warping head: 2D correspondences from a query view to each view, with visibility and confidence.
- 3D tracks are not regressed: the 2D match is lifted by sampling the target view's metric point map. So a point hidden in a frame has no 3D position of its own.
- Moving-object mask head: motion readout plus a frozen SAM 2 encoder, labels by sequence-level object motion. One mask per pixel, no instances, no rigid moves.

Key numbers

- Video depth, Table 2 (tables/geometry_results.tex, sequence scale and shift), AbsRel Sintel / Bonn / KITTI: Pi4 0.160 / 0.043 / 0.036; Pi3X 0.189 / 0.038 / 0.034; Pi3 0.211 / 0.044 / 0.037; VGGT-Omega 0.201 / 0.117 / 0.049; DA3-Giant 1.1 0.210 / 0.048 / 0.053; DVLT (117M) 0.211 / 0.045 / 0.060. Sintel ATE: Pi4 0.032, Pi3 0.073, VGGT-Omega 0.092, DA3 0.105.
- Tracking, tables/tracking_evaluation_results.tex, Track4World protocol (its subsets of ADT, PointOdyssey, PStudio; 16 and 50 frames averaged), 3D APD / AJ on ADT: ARROW 77.95 / 71.76, Pi4 72.90 / 66.30, CoWTracker + VGGT-Omega 70.76 / 65.05, TAPIP3D + VGGT-Omega 70.32 / 63.50, Track4World 65.78 / 60.28, MoSE3 64.64 / 59.07. Not the official TAPVid-3D protocol.
- Multiview Kubric (4 cameras, 24 steps), 3D APD: ARROW 69.40, Pi4 65.67, TAPIP3D 64.72, MoSE3 54.87.

For our design

The light frozen geometry pick of question 5. Its motion branch is per pixel and visible only: no objects, no rigid moves, no hidden points. Limitations name camera-object motion confusion on weak backgrounds.

How much was read

TeX: method, tables/geometry_results.tex, tables/tracking_evaluation_results.tex, tracking_evaluation, limitations (17 Dec 2026). README licence table.
