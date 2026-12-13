# To do

This document is managed by the humans. Only edit if human asks for your help.




- later, move membership to 3d: which object a point belongs to comes from the object's 3d shape, not the 2d mask (ceiling 0.955 -> about 1).
- tracker, flagged against FoundationPose and SAM 2, in order:
  - shape input from the real mesh (MOVi twin, GSO), not the tracked dots (inputs agent preparing).
  - mask loss on the dense true masks every frame, not query points; path loss on the object's own points.
  - small objects are a blurry 16x16 grid of frozen features (FoundationPose sees 160 px).
  - the memory also keeps the masks drawn in past frames (SAM 2).
  - a score for whether the object is visible (SAM 2).
  - the window shrinks to the visible part under occlusion; it should cover the whole object.
  - small: the motion guess loss cannot fall in pre-training; clips drawn with repeats, not shuffled; no image augmentation with cached features.
- later: detector to remove the true starts, physics, the 3D-Fixer shape organ, real training data, the wasted memory-attention compute.
