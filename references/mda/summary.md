# Keeping depth edges and thin things sharp from one image

Read 23 Dec 2026 from the TeX of each paper and the code named. Nothing was run by us.

## MDA (arXiv 2606.02552, June 2026)

Code github biansy000/MDA, Apache-2.0. Weights on Hugging Face, sy000/MDA: DA3 Giant 5.4 GB, VGGT 4.6 GB; no small one.

Each pixel gives 4 depths with a probability and a width each, trained with a mixture likelihood, and the most likely one is picked. Only the last layer of the DPT head is replaced, started as copies of the old one plus noise. Training: 1,000 steps on the new layer, 5,000 on the DPT head, 5,000 with the local attention layers too; learning rate 1e-4, batch 48, synthetic data with Hypersim in it.
Files: src/training/losses.py, src/depth_anything_3/model/mog_inference.py, src/depth_anything_3/model/dualdpt_mog_sky.py.

Edge point clouds, accuracy / chamfer, lower is better:

| set | before | with MDA |
| --- | --- | --- |
| NRGBD, DA3 | 57.0 / 50.0 | 25.0 / 35.5 |
| HiRoom, DA3 | 42.0 / 40.0 | 31.0 / 34.5 |
| 7Scenes, DA3 | 41.0 / 50.0 | 37.0 / 42.0 |
| NRGBD, VGGT | 60.0 / 62.0 | 28.0 / 38.0 |

What gave it (NRGBD edge accuracy): DA3 57.0; the same data and training, one depth 54.0; several heads with L1 50.0; several heads blended, MoE3D style 56.0; mixture 25.0.
Pick or average (same trained model): most likely depth 25.0, heaviest one 26.0, average 114.0. HiRoom 31.0, 31.0, 67.0.
How many depths (NRGBD edge chamfer): 2 36.0, 4 35.0, 6 37.5, 8 38.0.
One image, on Marigold V2, Hypersim test, soft edge error at 3 / 5 / 7 px: 0.352 / 0.333 / 0.320 to 0.329 / 0.310 / 0.298.
Whole depth AbsRel: KITTI 0.061 to 0.044, Sintel 0.307 to 0.223, Bonn 0.049 to 0.053.
It reports no boundary F1, and no score on thin objects alone.

## Boundary F1 of the leaders

The score is Depth Pro's: apple/ml-depth-pro, src/depth_pro/eval/boundary_metrics.py, SI_boundary_F1. A neighbouring pair is an edge if the ratio of the two depths passes a threshold, 10 thresholds from 1.05 to 1.25, weighted to the larger. Numpy only. SI_boundary_Recall is for when the truth is only a mask. MoGe has it in torch with a valid mask: microsoft/MoGe, moge/test/metrics.py, boundary_f1. It changes a lot with output resolution (SurGe supplement), so compare at one resolution.

Depth Pro 2, its sharpness table, iBims / Middlebury / Sintel / Spring / DyDToF:

| model | F1 |
| --- | --- |
| Depth Pro 2 H+ | 20.5 / 21.9 / 40.2 / 16.3 / 31.6 |
| InfiniDepth | 20.4 / 17.6 / 44.8 / 11.8 / 30.5 |
| MoGe-3 | 22.2 / 6.2 / 37.1 / 9.5 / 27.5 |
| Depth Pro | 19.5 / 7.9 / 36.3 / 12.7 / 24.8 |
| Pixel-Perfect Depth | 20.4 / 6.1 / 34.9 / 10.1 / 27.7 |
| MoGe-2 | 20.6 / 2.9 / 32.2 / 8.4 / 23.0 |
| DA3 | 8.0 / 3.6 / 7.9 / 3.4 / 7.6 |

What gave it:
- Depth Pro 2: input resolution, F1 24.1 to 57.7 on DynamicReplica; its gradient loss, 3.5 points over Depth Pro's first-order one.
- MoGe-2: synthetic data only 13.3, raw real data added 10.3, cleaned real data 12.5.
- MoGe-3: the 3D refiner raises local 3D accuracy, F1 only 15.6 to 16.0 over 3 steps. It says itself that regression leaves flying points at edges.
- SurGe: at the same resolution as MoGe-2, 0.2 to 1.4 points.
- MoE3D (2601.05208): several depths blended by weights on VGGT, own F1 NYU 0.232 to 0.319, Sintel 0.279 to 0.318; backbone trained too.

## Does knowing the object sharpen the edge

- Kim et al. (2206.03048, CVPR 2022): a given mask; object and background depth each completed past the edge, then each pixel takes one by the mask. Hypersim, depth boundary error accuracy / completeness: DPT 2.071 / 6.190; mask as input, one depth 1.599 / 5.411; two layers 1.491 / 5.087. Most of the gain is having the mask, the pick adds the rest. A refiner after the depth network; very thin edges stay hard. No code found.
- SHED (2601.22529, 2026): the network groups superpixels into segments and hands depth features back down the same groups, by soft shares, not a pick; no masks given. NYUv2-OC++ edge error accuracy / completeness: DPT 6.395 / 1.438 to 5.713 / 0.608. Whole depth AbsRel 0.132 to 0.130. Trained from ImageNet, compared with DPT only. No code found.
- MoDOT (2505.21231): learning occlusion edges beside depth RMSE 0.6948 to 0.6583, object outlines 0.6736. No depth edge score.
- InstanceDepth (ICCV 2025): an object head giving a mask and a mean depth per object: REL 0.0506 to 0.045 on its own set. No depth edge score.
- Instance convolution (2112.01521): superpixels, see inst_conv/.

Not found: an object head in the same network where each pixel picks its object's depth or the background's, scored at depth edges.

## Not checked

Memory of any of these on 8 GB; the code was read, not run. SharpDepth's numbers (2411.18229). Whether mixture depth helps a small model, or thin objects by themselves.
