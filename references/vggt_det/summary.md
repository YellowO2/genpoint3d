# VGGT-Det

Source: arXiv 2603.00912 (CVPR 2026). TeX read in part. Code not checked.

What it does

3D boxes from many indoor pictures without given cameras. VGGT is frozen; a DETR decoder with 256 object queries reads its layers 4, 11, 17 and 23, shallow to deep. Queries start where VGGT's attention lands on objects.

Key numbers

- ScanNet mAP@0.25: plain decoder 41.4, queries started from attention 44.2, full 46.9, 4.4 above the best other method without cameras; ARKitScenes 8.6 above.
- Trained 2 days on 8 H800.
- No test with DINO in place of VGGT seen. Static rooms; boxes only, no motion.
