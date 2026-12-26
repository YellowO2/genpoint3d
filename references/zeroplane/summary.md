# ZeroPlane (2506.02493, CVPR 2025)

What it does: one image to plane masks, each with one facing and one distance, chosen from a list and then corrected. Learned on 10 sets, some of them synthetic streets.

Numbers
- Streets never trained on (tab::mixed), share of planes found within 1, 3 and 10 m of depth: ParallelDomain 27.7, 44.7, 64.0 against PlaneRecTR 19.1, 35.5, 51.9; ApolloScape 12.3, 46.4, 62.1.
- Against fitting planes to per-pixel depth afterwards (supplement, monodepth_fitting; the set looks like NYUv2), found within 0.05 and 0.1 m: 8.5 and 17.9 against Depth Pro with RANSAC 3.6 and 9.1.
- Planes under 200 pixels are dropped from the labels (supplement).

For us: planes said directly beat planes fitted to depth, in rooms; Pixel-wise Planarity later turned that around on streets. Street depth is metres off, and thin things are never taught.

Code MIT, github jcliu0428/ZeroPlane; weights open (HF jcleo0428/ZeroPlane-Dust3R, 7.1 GB).

Read: main tables and part of the supplement.
