# MoGe-3

Source: arXiv 2607.17967 (Microsoft). TeX in source/. Code MIT, weights moge-3-vitl and moge-3-vitg, CC BY-NC-SA 4.0.

What it does

One image to a point map: MoGe-2 plus a sparse 3D U-Net that refines the predicted points, so features meet by closeness in 3D, not in the image. Blames twisted fences and smeared poles on decoding 3D in a 2D grid.

Key numbers

Local point delta0.01: 55.9 (ViT-L), MoGe-2 46.6, Depth Pro 45.2, DA3 44.7. A 2D refiner of the same size does not help; the refiner without DINO features is clearly behind (ablation). ViT-L 370M, 121 ms with 3 steps.

How the refiner works (sec 3; code moge/model/v3.py, commit 7ff472d)

- The base model makes a first point map. Then 3 rounds, in training and at inference (refine_steps, default 3): each pixel becomes one voxel (row, column, rounded D log depth), a sparse 3D U-Net lets only voxels near each other in 3D talk, DINO features join at its bottleneck, and it gives each pixel a small change of log depth. The rays stay. A pole and the wall behind it lie far apart in the voxels, so they do not mix.
- Losses, after every round and on the first point map: global point loss, MoGe's local loss (regions of points near each other in 3D, each shifted onto its truth, scales 4, 16, 64) and an edge-angle loss (directions between neighbour points). The refiner learns from synthetic data only.
- Ablation (Table ablation, frozen MoGe-2 base, trained at 3 rounds, tested at 5), local point delta0.01: base 46.6, 2D refiner 47.0, RGB in place of DINO 49.7, 3D refiner 55.1; D 100 / 200 / 300 / 400: 53.2 / 55.1 / 52.0 / 50.4. Only the 3D step separates the 2D and 3D rows, so the gain is the step, not the losses.
- Most of the gain comes in the first round, flat at about 5 (refinement steps figure).
- refine_steps=0 gives the base alone; return_per_step=True gives every round.

For our design

The strongest seen-side result on thin things, with no objects in it. Pi4 uses the same refiner (pi4/summary.md).

How much was read

TeX: intro, method, main tables, ablation, limits; 26 Dec 2026: the losses and training setup in the supplement, v3.py. Limit: leaves flying points at edges.
