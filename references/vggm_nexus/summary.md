# VGGM-Nexus

Source: arXiv 2612.22103 (15 Dec 2026). Code sailor-z/vggm-nexus: inference and two checkpoints out (Hugging Face Sailorzc/vggm-nexus); evaluation and training code to come.

What it does

A VGGT-Omega (1B) encoder plus a sparse-to-dense head: a query (source pixel, target time) grows into a patch of 3D points by cross-attention to the target frame; each point is a depth plus two ray offsets. One model for tracking, cameras, point maps and depth.

Key numbers

- TAPVid-3D minival, first 48 frames, no true intrinsics, camera-frame APD DT / ADT / PS (tables/tapvid3d.tex): VGGM-Nexus 18.1 / 35.4 / 20.4; D4RT 34.5 / 31.9 / 18.6; TrackEverything 16.5 / 41.6 / 7.2; CoTracker3 plus VGGT-Omega depth 16.3 / 40.3 / 6.8; SpatialTrackerV2 8.3 / 34.5 / 10.4.
- 230K points over 64 frames in 4.3 s on a GH200.

For our design

- Not a leader on ADT. The useful line is that a plain 2D tracker lifted by VGGT-Omega depth reaches ADT APD 40.3 on this protocol, a cheap baseline beside TAPIP3D.

Read: method start, TAPVid-3D table and setup. Not read: appendix.

Query head (18 Dec 2026)

(a) Root query = bilinear sample of the coarsest source-frame feature at (u,v): q4 = B(F4^s, [u,v]). Source and target camera tokens condition via AdaLN.
(b) Head (SDP): target-frame-only cross-attention at each pyramid level, with AdaLN modulation from the source and target camera tokens; transposed-conv upsampling 1x1 to 3x3 to 7x7 to a 15x15 patch of points with source-feature fusion; no self-attention across queries; one pass.
- "we let the decoder attend only to the target frame" (method, target-frame cross-attention)
- "each root query is decoded independently" (method)
(c) Outputs: 3D point per patch element at target time by steered-ray lifting (depth z plus two ray offsets in the source camera). A trajectory comes from querying each target time.
(d) Cost (tab:supp_cost, 230K points over 64 frames, includes encoder): VGGM-Nexus 1164.7M parameters, 966 T FLOPs, 12.4 GB; ARROW 55,340 T, 14.9 GB; OpenD4RT 6,420 T, 11.4 GB. With 128 queries over 64 target times: 486 T against 4RC 1,262 T and V-DPM 85,085 T. Seconds per query not copied.
(e) Ablation (tab:ablation_design, WorldTrack APD): A (no source fusion, no progressive) 78.97; B with source fusion 81.93; C xyz parameterization 82.71; full 82.97. AdaLN: 83.00 without, 82.97 with, dynamic APD 80.90 to 81.34 (tab:supp_adaln). Decoder width and head parameters not read.
