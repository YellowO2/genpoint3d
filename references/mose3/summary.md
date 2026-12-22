# MoSE3

Source: arXiv 2610.03716 (NeurIPS 2026 spotlight).

What it does

Monocular RGB video on a frozen pi3 backbone with a trainable tracking branch: from a chosen query frame, dense 3D tracks in every frame, visibility, and a per-pixel rigidity embedding. Per-pixel SE(3) from the query frame to each frame is a differentiable weighted Horn fit over the tracks, weighted by embedding similarity. Objects come only afterwards, by HDBSCAN on the embedding and one refit per cluster.

Key numbers

- tab:main_se3, object level with rigid clustering: HO3D RRE 17.96, ADD 2.06 cm, IoU 0.709; iTACO RRE 10.76, IoU 0.784. SpatialTrackerV2 on HO3D: RRE 32.56, IoU 0.385.
- tab:main_tracking, Track4World world-coordinate protocol, not TAPVid-3D AJ/APD: average 0.594 (L-16), 0.595 (L-50); Track4World 0.585, 0.540.
- Training: 64 H100, 160k steps, 16 to 24 frames; Kubric (CoTracker3 split), Art-Kubric, Syn4D, SynthVerse, PointOdyssey, DynamicReplica (appendix).

Limits for us

No object list, no objectness, all relative to one query frame (late objects need another query frame); RGB only, no given depth.

For our design

The SE(3) loss through a differentiable Horn fit, weighted by learned membership, is a way to get per-body poses trained end to end. Art-Kubric (5,000 scenes, per-link SE(3) truth, per-pixel rigid-part labels, generator public, data CC BY-NC 4.0) is ready training data with object poses.

Code: github.com/mose3-tracker/MoSE3, BSD-3, inference code and weights (Hugging Face mose3-tracker/MoSE3); no training code seen.

How much was read

TeX: method, tab:main_se3, training appendix (13 Dec 2026). README and LICENSE.

Regressed or fitted motion (22 Dec 2026, tab:abl_combined, tab:full_ablation)

- iTACO per pixel: SE(3) regressed directly 24.57 deg, 19.05 cm ADD; Horn fit on predicted tracks 17.27 deg, 14.09 cm.
- Per object, rotation: iTACO 22.49 against 14.66 deg; HO3D 36.18 against 24.57 deg.
- The fit without the SE(3) loss through it 23.90 deg; tracks only, then fit 24.30 to 31.11 deg. The gain needs the loss through the fit.
- Code: the fit is mose3/utils/per_point_se3.py and se3_fit.py (weighted centroids and covariance, Horn quaternion).
