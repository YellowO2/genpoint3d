GenFlow (arXiv 2403.11510): 6D object pose refinement by optical flow, render and compare on crops.

Crop: sec/3_method lines 18, 166, 171: coarse stage at 224, refinement at 256 (as read). Crop is around the object, not the whole image.
Read: three lines of the method. Margin not checked.

## Refiner in detail (read 15 Dec 2026, sec/3_method.tex, sec/4_experiments.tex)

- Render RGB, depth and mask at the current pose, 256x256 crop with adjusted intrinsics; the image crop at the same window (l.52-53, 171).
- Shared ImageNet ConvNeXt feature encoder on both, plus a context encoder on the render; all-pairs correlation volumes at 1/4 and 1/8 by dot product (l.56-57, 172-173). Trained, not frozen.
- Two cascaded GenFlow modules (1/8 then 1/4): ConvGRU outputs flow, upsampling mask, certainty, pose sensitivity; weight = certainty x sensitivity; render pixels lifted by render depth; 3 detached LM steps plus one Gauss-Newton step; the correlation lookup uses the pose-induced flow, not the raw flow, so matches obey the 3D shape (l.59-138).
- RGB-D: after each outer step, RANSAC-Kabsch on flow plus input depth, certainty-filtered (4_experiments l.213-218).
- Iterations: 8 GRU updates inside, 5 outer updates, each with a fresh render (4_exp l.19-20, 47). 98.2 ms per outer update vs MegaPose 66.5 ms, RTX 3090 (l.63).
- Training noise: Gaussian std (0.01, 0.01, 0.05) on translation (text says cm, meant m as in Co-op) and 15 deg per Euler axis (l.156-157).
- Loss: sum over 8 updates with weight 0.8^(j-N) of L1 flow EPE + alpha certainty BCE (depth-consistency target) + beta disentangled point matching pose loss (l.178-203); alpha, beta not given in the text.
- Data: MegaPose's 2M BlenderProc images, ShapeNet and GSO (l.151-152).
