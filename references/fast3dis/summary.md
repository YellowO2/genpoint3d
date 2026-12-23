# FAST3DIS

Source: arXiv 2603.25993.

What it does

Indoor static scenes, several views: 80 queries, each with a learned 3D anchor, on Depth Anything 3, one mask per object with no clustering. Also a contrastive loss on the mask features and a penalty when queries overlap.

Key numbers

- AP25 / AP50 / AP (table quantitative): ScanNet V2, IGGT (tags, HDBSCAN) 28.7 / 11.2 / 2.8, theirs 31.6 / 9.6 / 3.8. ScanNet++ 10.0 / 2.2 / 0.6 against 14.7 / 3.5 / 1.0. Replica 15.2 / 3.9 / 1.1 against 30.3 / 13.8 / 5.1. Different backbones and training data, so not a controlled test of queries.
- 30 views: 7.9 s against 910.8 s for IGGT with HDBSCAN on the GPU.
- Without the contrastive loss and the overlap penalty, several queries claim one object and outlines blur; shown in pictures only, no numbers.
- Scenes of 100 to 200 objects are held back by its 80 queries, it says.

How much was read: TeX, by search, losses, tables and ablations (24 Dec 2026). No code looked for.
