# Fast pose tracking of rigid objects with compact pose graph optimization

arXiv 2610.11815. Model-free RGB-D tracker: each frame is matched (RoMa v2 or any matcher) to t-1 and up to K=5 past keyframes chosen by rotation radius and farthest sampling around a constant-velocity guess; correspondences lifted by depth, a weighted fit per edge with its inverse-Hessian covariance, iSAM2 over a compact SE(3) graph (sec/3_method.tex l.3-111). 10 fps on an H100, matching about 0.05 s per frame (4_evaluaion l.45-48).

- Compare: real past frames (keyframes), no object model and no render.
- Its claim why it beats FoundationPose (ADD on 3 of 4 sets, most on HOI4D): "FoundationPose's tracking mode refines each pose ... conditioned only on the previous frame", while its loop closures reach back to earlier frames (4_evaluaion l.34).
- Adjacent K frames instead of farthest sampling: "severe pose degeneration" (l.126).

Read: method and evaluation, by grep.
