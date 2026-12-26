# Fine-to-Coarse Cuboid Abstraction (Kobsik, Eurographics 2026)

A trained network: 2048 points in, cuboids out; training starts with 128 shapes and is forced down to 7. Code and checkpoints out (repo/, e47f033), research use only. One network per class (airplane, chair, table, human).

Paths in repo/cuboid_abstraction/v6/. Loss = 1 surface + 10 volume + 0.001 abstraction (model.py:97-101, main.py:37-39):
- volume (model.py:123-132, loss_functions.py:20-32): points sampled inside each cuboid to the nearest inside point of the object, and back.
- surface: each point to the nearest shape that exists, by chance (loss_functions.py:164-214); the same idea as ours.
- count: a schedule 128 to 7; the top ones by exist are told 1, the rest 0 (model.py:136-150, loss_functions.py:262-267); dropped for good at each val.
- Start: every shape on (exist bias 1), no turn, no shift (cuboid_decoder.py:155-166).

IoU 51.9% on ShapeNet as measured by 2607.05568.
For us: the count comes from a schedule, so no fewer-cost can win against the fit.
Read: v6 code; paper in part. Nothing was run.
