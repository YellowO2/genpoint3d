# CoWTracker (arXiv 2602.04877, Feb 2026)

Dense tracker (every query-frame pixel to all frames), no cost volume. Backbone VGGT (fine-tuned) plus DPT upsampler to stride 2; head is K=5 iterations of: bilinearly warp each target frame's features to the query frame at the current displacement, concatenate with query features, displacement and hidden state, run a space-time ViT (2 spatial blocks then 1 temporal block interleaved), predict a residual. Outputs: 2D displacement per frame, visibility and confidence (sigmoid on final hidden state). Offline, whole clip.

Key numbers
- Runtime table (H100, FlashAttention-3, 336x560, K=5): 10 frames 0.27 s total (backbone 0.10, tracker 0.17), 37 FPS, 6.96M points/s; 100 frames 5.35 s, 18.7 FPS, 3.51M points/s.
- Ablations table (DAVIS / RGB-Stacking / RoboTAP delta_vis): iterative no 71.4 / 90.0 / 79.4, yes 78.0 / 92.8 / 83.4; no warp 54.6 / 85.5 / 73.8; AllTracker head on same backbone 72.0 / 89.5 / 80.6; stride 1/16 70.9 vs stride 1/2 78.0.
- Iteration figure: largest gain K=1 to K=2, stable around K=5.
- Head parameter count: not stated in the TeX.

Quotes
- Sec 3.3: "there is no correlation volume computation in the head"
- Sec 3.3: "the cost of running the head scales linearly with the number of targets T, the feature resolution |P|, and the number of iterations K"
- Sec 4.3 ablation: "Multiple refinement steps in the warping head significantly improve performance"
- Suppl runtime: "tracks around 6-7 million points per second and runs at over 30 frames per second" (clips of 40 frames or fewer)

Read: method, experiments, ablations, runtime table, limitations. Not read: flow tables, memory analysis figure.
