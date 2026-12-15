# Robust 6-DoF object pose tracking with built-in recovery (ICG+ with texture)

arXiv 2607.23468, RA-L 2026 (Woven by Toyota, Bonn). Model-based RGB-D tracker with no learned refiner: ICG+'s region (contour lines) and depth (model point to depth point) terms, plus SuperPoint matches to up to 10 stored keyframes lifted by the model and depth, in one Gauss-Newton fit; a reliability check and re-detection on failure. 57.6 Hz.

- Compare: the CAD model's silhouette and depth against the frame, and 2D keypoints against past keyframes (opra2025ral.tex l.217-234, 292-302). No render-and-compare network.
- YCBInEOAT ADD / ADD-S 93.14 / 96.57 vs FoundationPose 93.09 / 96.42 (README table).
- Ablation (tab:abl_add_adds, l.730-745): ICG+ with SIFT, 1 keyframe 90.79; + 3D distance residual 91.53; + SuperPoint 92.60; + 9 keyframes 93.00; + keyframe store 93.14. The gain over plain ICG+ comes from keyframe feature matches.
- Limit: recovery only from views seen since tracking began (Limitations).

Read: method, ablation, limitations, by grep.
