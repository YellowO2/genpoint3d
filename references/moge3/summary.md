# MoGe-3

Source: arXiv 2607.17967 (Microsoft). TeX in source/. Code MIT, weights moge-3-vitl and moge-3-vitg, CC BY-NC-SA 4.0.

What it does

One image to a point map: MoGe-2 plus a sparse 3D U-Net that refines the predicted points, so features meet by closeness in 3D, not in the image. Blames twisted fences and smeared poles on decoding 3D in a 2D grid.

Key numbers

Local point delta0.01: 55.9 (ViT-L), MoGe-2 46.6, Depth Pro 45.2, DA3 44.7. A 2D refiner of the same size does not help; the refiner without DINO features is clearly behind (ablation). ViT-L 370M, 121 ms with 3 steps.

For our design

The strongest seen-side result on thin things, with no objects in it.

How much was read

TeX: intro, method, main tables, ablation, limits. Limit: leaves flying points at edges.
