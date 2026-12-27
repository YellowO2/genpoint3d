# STORM (2501.00602, ICLR 2025)

Driving video to one Gaussian per pixel, with 16 learnt motion tokens. Each token gives a velocity; each Gaussian's velocity is a softmax mix of them. Taught by rendering colour, depth and sky, with no motion labels.

Numbers: Waymo flow EPE3D 0.276 m, NSFP 0.698, NSFP++ 0.711 (tab scene_flow_estimation). The number of tokens hardly matters, best at 16. NuScenes PSNR 24.90 against GS-LRM 24.53, Argoverse2 24.80 against 24.49, trained for each.

Taking the largest weight of each Gaussian groups what moves alike, though nobody told it to. Shown as a figure only, no segmentation score. Training falls apart without the penalty on velocity size.

For us: grouping by motion after the fact, learnt in one pass from video, does work on cars. Limits: no turning, constant speed over 2 s, true cameras, driving only, one Gaussian per pixel and no solid shape.

Read: method, experiments, ablations. No code read.
