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
