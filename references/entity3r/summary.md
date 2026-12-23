# Entity3R

Source: arXiv 2611.35909.

What it does

Class-agnostic entities and geometry from a video: learnable queries read all frames' tokens at once and give one mask per entity through the clip. VGGT-Omega geometry features plus a high-resolution DINOv3 branch, a Mask2Former pixel decoder (1/32, 1/16, 1/8, mask at 1/4), six blocks with masked attention and deep supervision. The nearest found to our object queries.

Key numbers (VEQ, VIPSeg / Waymo)

- tab:data_ablation: 25% of the data 64.2 / 35.3, 50% 67.9 / 37.7, 75% 70.1 / 39.2, all 71.2 / 40.3.
- Encoders frozen 63.3 / 35.1, tuned 71.2 / 40.3.
- Clustering 62.6 / 31.1, queries 71.2 / 40.3. VGGT 69.7, VGGT-Omega 71.2 (VIPSeg).
- tab:ablation: queries inside the backbone (SegVGGT's way) 64.8, after it 71.2 (VIPSeg). Decoding 1 to 2 frames at a time then matching 71.4 / 42.1, all frames at once 71.2 / 40.3.
- Training: 32 H20, 160K iterations, encoders lr 1e-5, the rest 1e-4; colour jitter, blur, grayscale.

For our design

Both less data and a frozen encoder cost it 7 to 8 points. Frame by frame decoding with matching is as good as one query over all frames.

How much was read: TeX method, implementation, ablations (22 Dec 2026). Code not checked; size of its EntityWorld dataset not looked up.

Queries, tags and picture size (24 Dec 2026)

- Same data and backbone (tab:data_ablation c), VEQ VIPSeg / Waymo: tags and clustering 62.6 / 31.1, queries 71.2 / 40.3.
- Without the high-resolution branch, trained again (tab:entity-seg): 63.7 / 27.9; with it 71.2 / 40.3. On Waymo this is worth more (12.4) than queries (9.2).
- The branch: DINOv3 ViT-L/16 on each frame alone at 1024 px wide, reading the geometry network's tokens made at 512 wide. Trained at lr 1e-5. The test does not separate the larger picture from the second pretrained encoder.
- IGGT4D trained on its data: 60.3 / 29.3 (58.1 / 27.1 as released) (tab:iggt4d_entityworld).
- VEQ here does not charge directly for false objects, so it cannot be compared with our IoU.
- Loss: 200 queries, Hungarian matching, BCE 2, dice 2, object or not 1, after each of 6 blocks. The first 80K iterations teach geometry only.
