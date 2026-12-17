# ARROW

Source: arXiv 2610.01314 (ARROW: Arbitrary Reconstruction and Tracking of 4D Observations in the Wild, RWTH Aachen), page vision.rwth-aachen.de/arrow

What it does

Feed-forward model for 3D reconstruction and 3D point tracking from arbitrary image sets, order-invariant queries against the whole encoded sequence (D4RT style), trained on DA3-Giant for 200k steps.

Key numbers (Table tab:tapvid3d-paper-ready, TAPVid-3D minival, no ground-truth intrinsics, camera coordinates, median scale per sequence; baselines copied from D4RT)

- ARROW: average AJ 24.8, APD 34.1, OA 86.3; ADT 36.0, 47.3, 90.2; DriveTrack 24.1, 35.0, 81.6; PStudio 14.1, 20.1, 87.0.
- D4RT: average 21.2, 28.3, 89.9; ADT 24.0, 31.9, 92.6; DriveTrack 25.7, 34.5, 87.5; PStudio 13.8, 18.6, 89.7.
- SpatialTrackerV2 there: average 14.0, 19.8; ADT 26.0, 34.2. CoTracker3 + VGGT: 10.2, 15.0.
- Also WorldTrack (64-frame clips, first-frame queries, first-camera frame, global median scale): best APD on all four sets (Table tab:worldtrack-paper-ready, numbers not copied).

Quote: "Code and weights are publicly available." (abstract)

For our design

The best minival number found with no ground-truth intrinsics; a query-decoder model on a pretrained geometry backbone, like Aion. Visible points only.

How much was read

tab/tapvid3d.tex, the abstract, Section 4 lines on protocol (11 Dec 2026). The release was not opened.

Query head (18 Dec 2026)

(a) Query q = (u, v, i_src, i_tgt, i_ref); token = rgb crop MLP + Fourier(u,v) MLP + MLP of the concatenated DA3 camera tokens (ID tokens) of source, target, reference. Crop is 9x9, source-centered.
- "combines local appearance, (u,v) coordinates, and the ID tokens of the queried observations into a latent query token" (sec 3, Query encoder)
(b) Head: 8 cross-attention layers, width 1280, 16 heads, as OpenD4RT; one pass, no self-attention between queries; context is DA3-Giant final-layer tokens of all frames.
- "Each latent query token independently cross-attends to F, with no self-attention between query tokens." (sec 3, Sparse decoder)
(c) Outputs per query at the target time: 3D position in the reference frame, confidence, (u,v), visibility logit, normal, source-to-target displacement.
(d) Cost: 1321.5M parameters whole model, 55,340 T FLOPs, 14.9 GB for 230K points over 64 frames (VGGM-Nexus tab:supp_cost, includes encoder; OpenD4RT 6,420 T, VGGM-Nexus 966 T). Query budget 1024 per input image in training.
(e) Ablations (appendix tab:ablation-paper-design, WorldTrack avg APD, change from final S5 80.01): patch-feature query initialization (bilinear sample of encoder features instead of crop plus Fourier) -1.39; frozen encoder -8.71; multi-level context +0.28.
- "converges faster initially, it yields lower final tracking accuracy" (appendix, additional results)
Decoder layer count was not ablated in the files read.
