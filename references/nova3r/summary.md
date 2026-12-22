# NOVA3R

Source: arXiv 2603.04179 (ICLR 2026). TeX in source/. Code Apache-2.0, scene weights out (scene_ae, scene_n1, scene_n2, 6.2 GB each), training code out.

What it does

One or two unposed images to the complete scene as a point cloud, not tied to pixels: VGGT variant plus a flow-matching point decoder. Static.

Key numbers

SCRREAM (tab:scrream), one view, complete CD: 0.048, LaRI 0.059, MoGe 0.063, VGGT 0.070. Seen side CD: MoGe 0.035, VGGT 0.041, NOVA3R 0.043, LaRI 0.057, so knowing the whole did not make the seen side better.

For our design

Points outside the view are dropped in training, so an object cut by the image edge is not completed. No objects and no depth head.

How much was read

TeX: method, tables; README. Speed not found.
