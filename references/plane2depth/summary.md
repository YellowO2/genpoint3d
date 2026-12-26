# Plane2Depth (2409.02494)

What it does: depth made from a set of learned planes that each pixel mixes.

Numbers: ablation on NYU, Abs Rel 0.086 without planes, 0.084 with facing and distance, RMSE 0.318 to 0.308; KITTI 0.049, level with the best per-pixel heads (0.049 to 0.050).

For us: on the usual depth scores planes are worth almost nothing; the scores do not look at flatness or thin things.

Read: tables only.
