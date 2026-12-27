# QuadricFormer (NeurIPS 2025)

Six street cameras, one moment, to a set of superquadrics with a class, scored as 0.5 m voxels.

- Start: 1,600 (to 12,800) learnt places, spread at random over the 100 x 100 x 8 m volume, the same for every scene; about 1.6 m half-size, no turn, zero feature.
- Move: 4 layers. Each places 13 points on the shape (centre, 6 fixed, 6 learnt), projects them into the pictures and reads there; then shapes talk through a sparse 3D convolution on a 1 m grid. The place is moved by at most 4, 4 and 1 m a layer; size, turn, exponents and class are written new each layer in the code (the paper says all are added on).
- Picture network: ResNet101-DCN pretrained for 3D car detection (FCOS3D), 4 scales, trained along at a tenth of the rate.
- Loss: class cross entropy (weight 10) and Lovasz on every voxel, on the last two layers. Truth: SurroundOcc's dense class voxels. Nothing on the shapes themselves.
- Occupancy of a point is exp(-f/2) for each shape, joined as 1 minus the product of the misses. Soft, not a surface.
- Prune and split: after a first training the smallest shapes are dropped, the same number of the largest are split, 2 more layers refine. 800 of 1,600: mIoU 19.41 to 20.12 (tab:crop). Not in the released code.

Score on nuScenes (tab: nuscenes results): IoU 31.22, mIoU 20.12; SurroundOcc, plain voxels, 31.49 and 20.30. 12,800 shapes: 32.13 and 21.11. The ablation table's 39.77 IoU at no pruning looks like a typo.

Sizes are held to 0.01 to 3.2 m. No motion, one moment, no unseen dataset.

Code: github.com/zuosc19/QuadricFormer, no licence file found, weights not out.

Read: whole paper, config, lifter, encoder, refine layer, head and the splat kernel.
