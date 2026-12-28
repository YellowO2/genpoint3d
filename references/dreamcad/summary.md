# DreamCAD (2603.05607)

A picture, points or text in; a skin of joined curved patches out (16 control points and a weight each, bicubic rational Bezier). No code found on 28 Dec 2026; the project page gives 404.

- How: a 32-wide voxel grid is made first, its outer faces each become a patch, and the network moves the control points, by a bounded step. Neighbours share their border points, so the skin has no gaps (Sec. 4.1).
- Two flow-matching stages, 50 steps, about 15 s from a picture (Sec. 5). Not one pass.
- The patches follow the voxel faces: up to thousands per shape (one example 2,364), more than the true CAD faces, by its own limits section; not a few large ones placed by the shape's own edges.
- Why the voxels first: patches said straight from the numbers come out apart or overlapping, and the losses alone do not join them (Sec. 4.1).
- Trained by Chamfer distance on over 1M meshes, no CAD labels.
- Picture in, Chamfer x1000: 4.12 on ABC, 20.16 on Objaverse things picked for looking like CAD (called out of distribution there, though both cover made things); BRepDiff 20.69 and 57.51 (tab:quantitative).
- Curves yes. Openings yes, small holes can be lost at the voxel stage. A joined skin, which it says can be turned into a valid CAD solid; the true faces and edges need a second step. An unclear picture can give no voxels, so no shape.

Read: method, experiments, limits. Nothing was run.
