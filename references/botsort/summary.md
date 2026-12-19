# BoT-SORT (2206.14651)

ByteTrack plus camera motion compensation (affine from sparse flow, applied to KF state and covariance), a KF state with width and height, and IoU and ReID cosine fused by min.

- Where to look: whole frame, KF plus CMC prediction used in the cost.
- Fast jump: CMC removes camera-caused jumps (ablation in tables/mot17_ablation_study.tex); object jumps are not handled.
- Re-found: cost min of IoU and cosine, theta_iou 0.5, theta_emb 0.25, EMA alpha 0.9, tracking 0.6, new track 0.7, first association 0.8.

Read: method, ablation table. Older method, scope cut.
