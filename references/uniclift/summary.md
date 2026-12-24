# Tags unsure at edges, and objects torn inside

Read 24 Dec 2026 from the TeX of each paper, by search. Nothing was run by us.

- UniC-Lift (arXiv 2512.24763, AAAI; Gaussians fitted per scene): a triplet loss whose positive and negative pixels are drawn from the outlines, on the tags after one linear layer. tab:ablations, PQ scene / mIoU: contrastive loss only 83.7 / 91.8, with the triplet loss and the layer 89.0 / 95.2. The triplet loss and outline sampling are not tested apart; its text says random triplets reach the same quality in 50k steps instead of 25k (supplementary).
- GARField (2401.09419, supplementary, Treatment of Clustering Noise): HDBSCAN leaves unsure pixels out as noise, some "because they lie on the boundary of two groups"; each gets the name of the nearest group in space, not in tags. No number.
- Kong and Fowlkes (1712.08273): mean-shift run inside training, the loss after every round; its gradient "focuses on fixing the embedding in uncertain regions, e.g. instance boundaries". The with and without table was not read.
- MDA (mda/summary.md): the same cheat in depth. Several answers and a choice, edge error 57.0 to 25.0; their average 114.0.
- Entity3R (entity3r/summary.md): queries against tags with grouping, same data and brain, 71.2 / 40.3 against 62.6 / 31.1; queries with frozen encoders 63.3 / 35.1.
