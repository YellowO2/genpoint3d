# SALC, Structure-Aware Correspondence Learning (2503.18671, CVPR 2025)

What it does: the turn of an unseen object between two RGB pictures, no depth and no object model. A CroCo backbone compares the two crops, 48 keypoints per object are found, the network predicts each one's 3D place in both pictures, and a weighted SVD gives the turn.

Key numbers (mean turn error, objects never trained on):
- CO3D, 10 unseen categories, 14.2 deg; Objaverse 15.3; LineMOD 27.2
- the same model regressing the turn from global features 21.97, dense regression 19.37 (tab:ablation2, CO3D). So regression does carry over when the two pictures are compared first; points and a solve do better.
- ready 2D matchers plus a solve are far worse at these large view gaps (SuperGlue 67.2, LoFTR 77.5)

For us: a turn carries over without a depth map when the two pictures are compared. Plain matching breaks when the views share little, so follow points through the frames in between, or use several anchor frames.

Trained 400 epochs, about 36 h on 4 RTX 3090. True boxes are given.

Read: method, experiments and tables from the TeX. Not the supplement, not the code.
