# GoTrack (2506.07155)

Model-based 6D pose refiner and RGB tracker. Code (inference only, no training code) in repo/, CC BY-NC. GT = source/sections, GR = repo.

## Refiner

- Render: RGB, mask and depth of the CAD at the current pose, pyrender with EGL, gray background. No xyz or normals input; depth only lifts flow to 3D (GR/utils/poser_util.py:142-145, GR/utils/renderer.py:13-20).
- Crop: 280x280 for both. A virtual pinhole whose axis passes through the centre of the 2D box of the model vertices at the current pose, padding 0.1, perspective warp. The real RGB is warped into the same crop camera and the template is rendered with it (GT/3_method.tex:20, GR/utils/crop_generation.py:416-441, GR/utils/data_util.py:244-262). Re-cropped every iteration.
- Online render at the current pose; reusing the 800 onboarding templates did worse (GT/4_experiment.tex:11).
- Network: frozen DINOv2 ViT-S/14-reg on crop and template, then a CroCo-v2 two-branch cross-attention decoder (12 blocks, dim 768, 12 heads), DPT head on the template branch. Per template pixel: 2D flow to the crop and a visibility. No correlation volume, no concatenation (GR/model/gotrack.py:53-127, GT/3_method.tex:35).
- Pose: template pixels lifted by template depth, 2D-3D pairs, EPnP-RANSAC (400 its, 4 px) then LM on inliers, visibility above 0.3 (GT/3_method.tex:26-30, GT/4_experiment.tex:11). Quality = inlier weight over all weight.
- Iterations: 5 at test, render redone each; trained for 1.
- Training: noise Gaussian 15 deg and 15 mm per axis (CosyPose style, code default; paper says "as in MegaPose"). Loss per masked template pixel: BCE on visibility + visible x L1 flow, weights 1 and 1 (GT/3_method.tex:39-47). Data MegaPose-GSO, 1M PBR images. Lr, batch, steps, clipping not given.
- Speed: refiner forward 40 ms on V100; no render time given (GT/4_experiment.tex:60).

## Tracking

RAFT-Small frame-to-frame flow propagates the inliers (6 ms); the template refiner is rerun only when the inlier ratio falls below 0.8, about every 50th frame on YCB-V (GT/3_method.tex:85-86). YCB-V RGB 69.3 ADD.
