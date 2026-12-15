# UA-Pose (2506.07996)

Model-free tracking with an incomplete model, CVPR 2025 style. No code (repo/ is a README only). UP = source/section.

- Model: BundleSDF-style object neural SDF from posed RGB-D frames, marching cubes to a closed mesh with vertex colours; 500 steps per SDF, hash grid 4 levels (UP/3_method.tex 3.2, UP/supple.tex:4-5). From one image: InstantMesh, scaled to the first-frame depth extent (3.5).
- Uncertainty: binary per vertex; seen in any reference view (mesh raster) = certain, else uncertain. Rendered as a binary map U beside RGB, depth, mask (3.2.2).
- Compare: FoundationPose refiner and scorer take the render as is; U is not an input and not masked out. U only filters hypotheses: drop if uncertain share of the render mask is above 0.5, or seen IoU (certain render mask vs test mask) is below 0.5 (Pose Selection, UP/supple.tex:20).
- Tracking: previous pose as the single hypothesis, 2 refiner iterations a frame (5 on frame 1), under 0.02 s a frame; frame 1 uses 504 hypotheses in under 2 s on an RTX 3090 (UP/supple.tex:9-19).
- Memory: up to 30 frames; add when seen IoU above 0.5 and at least 10 deg from the last added (UP/supple.tex:21).
- Completion: when seen IoU falls under 0.7, retrain the SDF on frames picked greedily for unseen area (first and last kept), about 30 s; every frame is worse (UP/4_experiment.tex:99, UP/supple.tex:11,22). With InstantMesh, swap to the trained model past 45 deg, using 24 renders of the generated mesh as extra supervision for unseen parts (UP/supple.tex:128-129).
- YCBInEOAT 89.99 ADD vs FoundationPose 68.52.
