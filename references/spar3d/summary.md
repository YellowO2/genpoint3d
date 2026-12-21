# SPAR3D (arXiv 2501.04689, Stability, CVPR 2025)

One image to a mesh in 0.7 s: a small point diffusion guesses 512 points of the whole object, then a regression mesher turns points plus image into triplanes and a DMTet mesh.

- Point diffusion: DDPM, 16 transformer blocks, width 1024, 512 points xyz+rgb; DINOv2 tokens joined with the point tokens; DDIM with CFG (method).
- Mesher: point encoder (12 layers, 512 wide) and DINOv2-L into a triplane transformer (4 two-stream blocks, 3072 tokens × 1024), 384² triplanes, MLPs and DMTet at 160; materials by RENI++ and AlphaCLIP. Trained with true point clouds as input.
- About 2.0B in all, about 10.5 GB.
- GSO (tab:gso): CD 0.120, FS@0.1 0.584; SF3D 0.137, TripoSR 0.145, InstantMesh 0.135 (36 s). Without the point stage CD 0.136 (ablation).
- Others: LaRI's GSO table CD 0.037 against TRELLIS 0.027; FlashVDM Uni3D-I 0.2679 against TRELLIS 0.3116.
- Points can be edited by hand and remeshed in 0.3 s.
- Weights gated, Stability community licence.

For us: an explicit sparse point cloud as the hidden-side guess is where seen depth points could go in; the mesher trusts the points because it was trained on true ones.

Read: method, experiments, ablations of the TeX.
