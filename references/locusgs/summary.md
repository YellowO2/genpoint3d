# LocusGS (2608.12825) and TokenGS (2604.15239)

Both: a few thousand learnt queries read posed pictures and each gives 64 Gaussians; taught by rendering. TokenGS queries are free (DETR style). LocusGS gives each query a 3D centre and radius, moved at every layer, and makes it look mostly at rays passing near it.

Numbers, DL3DV PSNR, same dataset for training and test (LocusGS main table):

| views | LocusGS, 3D anchor | TokenGS, free | DepthSplat, per pixel |
| --- | --- | --- | --- |
| 2 | 20.90 | 19.58 | 19.31 |
| 4 | 24.80 | 23.44 | 23.12 |
| 6 | 25.78 | 24.16 | 24.19 |

LocusGS ablation (tab:LocusGS_structural_ablation): full 24.284; centres not tied to the anchor 22.079; attention by content only 22.751; no radius 23.640; loss on the last layer only 23.549.

TokenGS: each free query settles at a similar 3D place in every scene (token correspondences figure). A loss that pulls Gaussians outside every view back in gives +0.4 PSNR. 256 extra queries conditioned on time carry what moves; tracks come out without track labels (Kubric, 16 held-out scenes).

For us: a query with a place of its own, corrected layer by layer and scored at every layer, beat a free one. Neither gives a score on a dataset it was not trained on, and Gaussians are not solid shapes.

Read: method, experiments and ablations of both. No code read.
