# Panoptic-DeepLab, and what replaced middles and arrows

Read 25 Dec 2026. Panoptic-DeepLab (arXiv 1911.10194, CVPR 2020): method, training, tables and discussion from the TeX, and the official detectron2 code (projects/Panoptic-DeepLab: target_generator, post_processing, panoptic_seg, config). Nothing run.

Every pixel gets a kind; a second decoder says a heat for middles and an arrow to the middle; thing pixels join the nearest peak.

## Its settings, against our middles.py (3f95bad)

| Setting | Paper or code | Ours |
|---|---|---|
| What gets a middle | things only; road, buildings and, on Cityscapes, poles are only a kind | every label, road, buildings and label 0 too |
| Arrow loss | on thing pixels only, plain mean over them, dy and dx summed | on all pixels, mean per thing then over things, halved |
| Grouping | only pixels the kind head calls a thing ("filter out stuff pixels") | every pixel joins a peak |
| Heads | own decoder with wide context (ASPP) for middles and arrows, 256 channels in the code; prediction at a quarter size, enlarged | heat from the shared 32-channel full-size map through two small convolutions; arrows add the brain's coarse notes |
| What is trained | whole network, 60k steps of 32 whole pictures (Cityscapes) | heads on a frozen brain, 300 steps of 2 in the overfit |
| Bump | 8 px in the paper, 10 px in the detectron2 config, on 1025x2049; that is 2 to 2.5 px at 512x256 | 3 px |
| Peak window | 7 (paper and config) | 5 |
| Threshold, top k | 0.1, 200 | same |
| Weights | heat 200 (squared error), arrows 0.01 (L1) | same |
| Middle | plain mean of the pixels, may fall off the thing | same |
| Arrow units | said at a quarter size, times 4 | times 64 |

- Small things weigh 3 (under 64x64 px) and the hardest 20% of pixels count in the kind loss only. Heat and arrows have neither.
- Nothing special for thin things. Cityscapes counts poles as stuff; Mapillary counts them as things.
- Ablation (Cityscapes val): squared error on the heat rather than cross-entropy +0.8 PQ; own decoder and context +0.7 PQ.
- Its own weak point (discussion, fig:failure): a long thing "is segmented into multiple small instances" because of scale.
- PQ, Cityscapes val 63.0, with Mapillary and multi-scale 67.0; COCO test-dev 41.4; Mapillary val 37.7, things 30.4 against stuff 47.4.

By arithmetic, not from a paper: with a 3 px bump at 512x256 and weight 200, saying zero at one middle costs 200 x pi x 9 / 131072 = 0.043 in that frame. So a heat loss of 0.020 can hide about one wholly missed middle in every two frames.

## Why the leaders left it

- MaX-DeepLab (2012.00759, CVPR 2021): the middle is a stand-in task that "makes it challenging to deal with highly deformable objects, or near-by objects with close centers". COCO val at similar cost 48.4 against 39.7 PQ for Panoptic-DeepLab (+8.7, sec. 4.1).
- Queries say whole masks, matched one to one with the true ones, so the training aim is the mask itself; no peaks, threshold, grouping or merging by hand.
- COCO val PQ (EoMT tab:sota_panoptic): Mask2Former with DINOv2-g 59.9, EoMT-g 59.2, MaskDINO 58.3, OneFormer and kMaX 58.0. Cityscapes val: OneFormer ConvNeXt-L with Mapillary 70.1; Mask2Former Swin-L 66.6; Panoptic-DeepLab with the larger SWideRNet 66.4, multi-scale 67.5 (Mask2Former tab. Cityscapes). On streets the gap is small, on COCO wide.
- Entity3R (entity3r/): queries against tags with grouping on the same brain and data, VEQ on VIPSeg / Waymo 71.2 / 40.3 against 62.6 / 31.1.

## Who still uses it

- A Simple and Generalist Approach for Panoptic Segmentation (2408.16504, centroid_pe/source): every pixel says its middle, DINOv2-L trained whole. COCO PQ 55.1, near EoMT-L 640 (56.0); Cityscapes 64.2 against OneFormer 68.5 (tab:cityscapes). Plain arrows "prone to significant imbalance": small, close things have near-equal middles. Its ablation: plain regression 38.0; loss only near edges 41.6; the middle said as sines and cosines 44.9; both 48.6.
- MambaPanoptic (2605.12640, 2026): heat for middles picks one mask kernel per thing, no arrows. Cityscapes 64.9, Panoptic-DeepLab R50 60.4 in its table; COCO 45.6 against Mask2Former Swin-T 53.2.
- Pull and push (De Brabandere 2017) lives on as a helper loss beside queries (kMaX and MaX-DeepLab pixel tags, kmax/summary.md) and in 3D models with tags (UniC-Lift, uniclift/).

## For our design

The loss, weights, threshold and middle are the paper's. What differs is what it is applied to and what learns it: stuff has middles, no kind says which pixels are things, small heads on a frozen brain. The paper gives no evidence for middles on poles as such; no score per kind was found.
Not read: Axial-DeepLab, the appendix's Mapillary per-kind results (none seen), deeplab2 code.
