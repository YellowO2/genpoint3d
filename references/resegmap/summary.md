# ReSegMap (arXiv 2612.34265, 22 Dec 2026)

Online 3D instance map from RGB-D and known cameras, no training. Pieces of objects are nodes, edges say same object, and the edges can be taken back later.

How torn pieces are joined (section Multi-Observation Temporal Correction): for two pieces both seen in a frame, one 2D mask covering both is a vote for, two masks a vote against. Hidden or unclear frames do not vote. Votes add up over frames with decay; score = (1 + for) / (2 + for + against). High joins, low splits, by a minimum cut so that a chain of weak links does not hold two objects together.

Key numbers

- SceneNN, 12 scenes (tab:module_ablation), AP: ordinary joining by overlap 16.7; plus joining by votes 12.7; the full method with cutting and splitting 19.4. Joining by votes alone makes it worse; it pays only together with the corrections.
- ScanNet200, 10 scenes (tab:temporal_ablation): full 25.7, without history 21.6.

For us

- A cheap thing to try on torn objects with no training: votes between pieces over the clip, with votes against as well as for, and a cut. Our guess: the votes need a second opinion (its masks come from a frozen Mask2Former), since our own map voting for itself would repeat a tear it makes in every frame.
- Its objects stand still while seen; it handles things that changed while out of view. For moving things the pieces' common rigid motion could be the vote, which it does not do.

How much was read: most of the method, all tables. No code found.
