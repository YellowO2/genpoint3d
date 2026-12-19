# Deep OC-SORT (2302.11813)

OC-SORT plus CMC, dynamic appearance (EMA by detection confidence) and adaptive weighting of appearance by how sharp the match is.

- Where to look: whole frame, KF prediction in the cost.
- Fast jump: Table ablation (MOT17, MOT20, DanceTrack val); DanceTrack test 61.3 HOTA (Table dancetrack) against OC-SORT 55.1.
- Re-found: appearance cosine fused with IoU, a_w 1.25, epsilon 1.0, alpha_f 0.95.

Read: method, ablation, settings. Older method, scope cut.
