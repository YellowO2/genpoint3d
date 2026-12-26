# PLANA3R (2510.18714, NeurIPS 2025)

What it does: two photos of a room, no camera given, to one small flat piece per image patch (size, facing, place), plus the camera move. Pieces come on a coarse grid (every 16 pixels) or a fine one (every 8) where the facing changes fast. Learned from depth and normals, no plane labels.

Numbers
- NYUv2 depth, one image (tab:mono_depth): Rel 0.132, RMSE 0.463, against MASt3R (per pixel) 0.152 and 0.51; PlaneRecTR 0.157.
- Two views (tab:recon_pose): ScanNetV2 chamfer 0.11 against MASt3R 0.21, F-score 92.5 against 74.9; Matterport3D 0.32 against 0.49.
- More pieces hardly help (tab:abl_primitive): 768 pieces chamfer 0.11, 3072 pieces 0.10.
- Training: 256 GPU-days on H20, started from DUSt3R weights (section 4).

Quote: "does not perform per-pixel primitive prediction" (overview figure).

For us: per-patch flat pieces already work, on rooms. The MASt3R gain mixes the pieces with four sets of indoor training, so it does not show that the pieces alone won. No score on thin things or streets; the finest piece covers 8 pixels.

Code Apache-2.0, github lck666666/plana3r, training code not released; weights open (HF DavidCSE/plana3r, about 2.2 GB, v2 needs no intrinsics).

Read: tables, method, not the supplement or the code.
