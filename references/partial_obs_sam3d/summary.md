# Test-time partial observations for SAM 3D

Source: arXiv 2609.10531

What it does

Guides SAM 3D or MV-SAM3D with depth rays.

Details, copied from the old README

- Test-time partial observations (arXiv 2609.10531): guides SAM 3D or MV-SAM3D with depth rays (surface voxel occupied, voxels before it empty). GSO-30, 1 view: CD 7.84 vs SAM 3D 16.8; SD 36.5 vs 53.5. With 2 and 5 views, SpaceControl beats it on CD (0.70 vs 1.45 at 5 views). Depth was rendered from the true mesh; no real clutter. No code link seen.

Video, never-seen side, scored: none found. Every paper below scores the whole shape, or held-out views, never the unseen part apart. Closest proxy: Ground-truth Sided Distance (GT points to prediction) in 2609.10531.

For our design

Its Ground-truth Sided Distance is the closest proxy to scoring the unseen side only.

How much was read

Body read through a page reader (5 Dec 2026).
