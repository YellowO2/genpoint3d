# VPT (2612.16380)

What it does: 6D pose of an unseen object from one RGB picture and its shape. For every voxel of the shape, hidden ones too, a transformer predicts the pixel it lands on; EPnP with RANSAC gives the pose. No depth map.

Key numbers:
- the same backbone, inputs and data with the pose regressed directly: the training loss converges, but YCB-V gives 3.2 AR, 24.5 deg and 0.32 m, against 71.1 with one pixel head and 74.4 with four (appendix, Direct pose regression)
- shape generated from the picture instead of the true one: turn error median 5.75 deg, mean 16.99; with the true voxels 3.90 and 8.95; the generator's own pose 20.09 and 47.83 (tab:cupid-comparison)
- worse shapes on LM-O: 64.4 as given, 58.7 at 2,000 faces, 48.9 at 500 faces, 58.9 without texture; not trained on spoiled shapes
- masks eroded or dilated cost 1 to 4 AR, a box only 57.8
- BOP seven sets 64.6, Co-op 58.4

For us: the depth of a match can come from our own shape, even a rough one. The hidden-voxel idea is a later option: it was trained on about 500K assets for 7 days on 8 RTX 5090.

Read: main paper and appendix from the TeX. No code is out.
