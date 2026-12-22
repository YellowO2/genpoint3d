# SegVGGT

Source: arXiv 2603.19926 (ECCV 2026). Code: IDEA-Research, inference and evaluation only.

What it does

3D instance segmentation from RGB views. 400 object queries read the image tokens after global attention in all 24 VGGT layers, then attend to each other. A separate DPT head gives half-resolution features; mask = query dot feature.

Key numbers (ScanNet200 val mAP)

- Table ab_joint (appendix): frame and global attention frozen 23.4, tuned 31.9.
- Table ab_tech: no guidance of where a query looks 26.7; a loss aligning its attention per frame with the object's visible area per frame 31.1; also in the matching cost 31.9.
- Table ab_layers: queries in the early 12 layers 23.8, late 12 30.5, all 24 31.9.
- Table ab_unified: a separate Mask2Former decoder on the tuned VGGT 22.4, 23.4, 16.7 with 6, 12, 18 layers.
- "unguided object queries normally struggle to localize the correct views" (method).
- Training: 1,201 ScanNet scenes, 2 to 24 random frames, aspect ratio 0.33 to 1.0, long edge 518; DINO frozen, attention tuned by LoRA rank 32 at lr 6e-5, new parts 2e-4; loss weights class 0.5, mask 1.0, alignment 0.5.

For our design

The two gains measured are tuning the backbone (+8.5) and guiding which frames a query looks at (+5.2). Entity3R finds the opposite on queries inside the backbone against after it.

How much was read: TeX method, experiments, ablations, appendix; repo (no training code) (22 Dec 2026).
