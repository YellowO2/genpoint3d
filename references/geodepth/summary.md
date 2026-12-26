# GeoDepth: facing and distance per pixel, on driving video

CVPR 2025, Wu and others. Read 26 Dec 2026: the authors' slides only; the paper's site refused the download. No code found.

Self-supervised. Each pixel gives a plane's normal and offset instead of depth, and depth follows from the ray. Pixels are pushed to agree by a loss inside the main flat regions, using cues over space and time, with a module that finds depth jumps; the losses themselves are not in the slides.

| KITTI (slide 20) | Sq Rel | RMSE | delta1 |
| --- | --- | --- | --- |
| depth per pixel | 0.751 | 4.471 | 0.895 |
| plane per pixel | 0.740 | 4.436 | 0.896 |
| and pushed to agree | 0.722 | 4.412 | 0.896 |
| and depth jumps found | 0.694 | 4.381 | 0.897 |

NYUv2 Abs Rel 0.134 against 0.142 for StructDepth (slide 18). Slide 10 shows normals and offsets are poor without the constraint.

For us: the outdoor copy of P3Depth's lesson. Swapping depth for planes alone gives 1.5% on Sq Rel; agreement and edges give the rest, and the whole is 8%. Nothing on thin things.
