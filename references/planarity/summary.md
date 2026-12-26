# Pixel-wise Planarity (2609.13246, ECCV 2026)

What it does: MoGe-2 (per-pixel depth and normals) gets one more head that says how flat each pixel's surroundings are. Flat pixels with the same facing and depth are then grown into planes. One image.

Numbers
- Streets, tab:combined_outdoor, share of grouped pixels within 2 cm of their plane: Synthia 93.2 against ZeroPlane 44.5; Virtual KITTI 2 94.9. Recall is low: 36.2 and 27.5.
- Trained on rooms only, tested on streets (tab:generalization_outdoor): Synthia 79.9 against ZeroPlane retrained 34.5; Virtual KITTI 2 62.1 against 22.5.
- Growing the planes: 4 ms at 480x640 (tab:rg_scaling).

The plane is refitted to the grouped points before scoring, so this says whether the right pixels were grouped, not whether the depth is right. The paper does not say in the metric paragraph whose depth lifts the points.

Quote: "Extremely small or thin planar structures remain challenging" (Limitations).

For us: the newest plane work keeps the per-pixel head and flattens afterwards. Good for road and walls, not for poles.

Code MIT, github alpayozkan/PixelwisePlanarity; weights MIT, open, 1.3 GB (HF alpayozkan/pxwplanar-moge2-planarity).

Read: main tables, metric, limitations, code readme.
