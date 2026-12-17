# 4RC

Source: arXiv 2602.10094 (ICML 2026), code Luo-Yihang/4RC (4rc/repo). Inference and evaluation code and weights out since 13 Apr 2026 (HF Luo-Yihang/4RC, plus a 4RC_geofinetune variant); no training code.

What it does

RGB video to depth, rays and camera per frame, plus, for a query frame q and any target time, a dense 3D displacement per pixel, so each query pixel's 3D position at any time (Sec 3.1 to 3.3, Eq 1 to 5). No objects, instances, rigid motions or masks; no masks, boxes or tracks as input.

Backbone (Sec 4.1, App A.1)

- ViT-Giant (DINOv2 size, 40 layers, dim 1536) with frame-wise and global attention, VGGT style; encoder and geometry head initialised from Depth Anything 3.
- A new motion decoder: 4 layers of self- and cross-attention; the target time enters as a time token through AdaLN, cross-attention reads the target frame's tokens; DPT upsampler from encoder blocks 19, 27, 33, 39.
- All trained end to end, nothing frozen. No parameter count given (about 1B by size).

Training (Sec 3.4, 4.1, Table 5)

PointOdyssey, Dynamic Replica, Waymo, Kubric (MOVi-F dense and CoTracker3 sparse), DL3DV, ScanNet++, MVS-Synth. Depth, ray, camera and motion losses with uncertainty weights; the motion loss has a velocity term.

Key numbers

- Table 1, Sim(3) RANSAC alignment, APD: Kubric dense 85.44, Waymo dense 56.63, PointOdyssey 85.86, Dynamic Replica 88.65, ADT 87.82, PStudio 87.32 (ADT and PStudio by the WorldTrack protocol). Table 7, global median scale: Kubric 55.38, ADT 84.28, PStudio 69.04. No AJ, OA or hidden split.
- Others' tables put it on TAPVid-3D ADT AJ / APD: SM4RT minival 30.2 / 38.5; Aion full length 18.0 / 24.7; 2612.04828 minival average 18.2 / 26.0. The tables disagree.
- Video depth (ARROW tab/video_depth.tex) AbsRel Bonn / KITTI / 7-Scenes 0.043 / 0.053 / 0.204. MOVi-F rigid motion EPE 0.289 in MoCA4D's table (SM4RT 0.233, MoCA4D 0.219).

For our design

Step one of our idea (DA3 trained further to give each pixel at any time), done. It stops at points: no pieces, no rigid moves, no bodies.

How much was read

HTML v2 sections 3, 4, Tables 1, 5, 7, App A.1, and the repo README, through a Sonnet agent (17 Dec 2026).
