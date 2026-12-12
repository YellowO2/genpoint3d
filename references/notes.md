# Notes that fit no single paper

Shape of a body from a video, compared by us on 28 Kubric val bodies (never-seen-side chamfer, lower is better, true depth): seen hull 0.133, 4DAnything 0.102 to 0.118, ShapeR all frames 0.102 (first 3 frames 0.131), fine-tuned 3D-Fixer 0.058.

Layered or per-pixel answers for hidden surfaces (LaRI, World Tracing, VolFill) give points per pixel, not bodies: the points still have to be grouped. The works that give a whole object (3D-Fixer, SAM 3D, 4DAnything, ShapeR) all take one object with a mask.

No work we read does all of: many bodies at once, frame by frame, with a whole shape per body. 4DAnything is the closest for shape plus motion, one object and the whole clip at once.

Knowing when a shape is sure enough to imagine: one short search (searches.md, 12 Dec 2026), snippets only, nothing read in full.
