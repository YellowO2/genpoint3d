# GeoUP

Source: arXiv 2608.13147 (Aug 2026). TeX read in part. Code not checked.

What it does

A VGGT-style ViT-L, tuned on driving data, as the backbone for 3D boxes, occupancy and planning.

Key numbers

- tab:baseline_comparison, nuScenes val, mAP / NDS: DINOv2-L 51.9 / 59.7; the same plus 12 fresh VGGT-style blocks 52.1 / 60.3; those 12 blocks started from VGGT's weights 54.6 / 62.0; 24 blocks 55.5 / 62.6; adapted to driving 56.4 / 63.0. A controlled test: geometry weights alone add 2.5 mAP.
- Main table: GeoUP 57.9 / 64.4; RayDN on DINOv3 ViT-L 49.9 / 55.3 (another detector).
- Limits, by the authors: heavy backbone, slow.
