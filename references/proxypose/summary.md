# ProxyPose

arXiv 2607.06555, 2026 preprint (venue not stated). "6-DoF Pose Tracking via Video-to-Video Translation". Read from TeX, 15 Dec 2026: abstract, the main table in sections/4_evaluation.tex, baselines and extra metrics in supp/supp_main.tex.

## What it does

A fine-tuned video diffusion model turns the input video and one marked pixel into a proxy video: a coloured polyhedron moving with the same rigid motion as the surface at that pixel. A classical solver (contours, PnP) reads the proxy's pose. Trained only on 35,000 Blender clips (Trellis-500K objects, dropped or flying, 64 frames). RGB only, no mesh, no mask.

## The one paper that puts 3D point trackers next to pose trackers on the same clips

Point-tracker baselines (supp, "CoTracker 3 + Depth Anything 3"): tracks lifted with DA3 depth scaled once to true depth at the prompt pixel, then Kabsch. Pixel level uses an 11x11 patch, object level all pixels in the true mask. FoundationPose (track) gets the CAD mesh and true depth. All poses are relative to the first frame, so its numbers sit well below the standard AUC ones (FoundationPose HO3D ADD 72.5 here, 93.4 in Point2Pose's run).

ADD / ADD-S % (Table supp:tab:extra-metrics):

| Method | HO3D | YCBInEOAT |
|---|---|---|
| ProxyPose, 1 query, RGB only | 82.5 / 91.7 | 72.4 / 84.2 |
| BundleSDF | 75.2 / 89.4 | 64.7 / 79.3 |
| FoundationPose, track, CAD and true depth | 72.5 / 88.7 | 64.1 / 80.8 |
| SpatialTrackerV2, object level | 71.6 / 89.0 | 59.7 / 81.0 |
| CoTracker 3 + DA3, pixel level | 70.0 / 87.1 | 59.5 / 75.9 |
| CoTracker 3 + DA3, object level | 67.5 / 85.7 | 63.5 / 78.5 |
| FoundationPose, registration per frame | 49.2 / 85.2 | 29.0 / 76.1 |

Main table (sections/4_evaluation.tex), HO3D / YCBInEOAT, rotation error ARE in degrees: FoundationPose 15.38 / 18.58, BundleSDF 14.28 / 13.88, CoTracker 3 object level 19.56 / 17.12, SpatialTrackerV2 object level 24.27 / 22.35, ProxyPose 5.13 / 15.07. Translation ATE in mm: SpatialTrackerV2 25.87 / 32.57, FoundationPose 25.44 / 50.19.

On their 14 synthetic clips SpatialTrackerV2 has lower ATE than FoundationPose (453 against 892 mm) but higher rotation error (40.9 against 28.9 degrees).

## For us

- Point tracks plus a rigid fit land within a few points of FoundationPose on ADD-S, and lose mostly on rotation.
- The baselines were run by the authors under their own relative protocol. In-the-wild failures of CoTracker 3 are shown by video only.
