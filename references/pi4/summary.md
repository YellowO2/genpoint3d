# Pi4

Source: arXiv 2611.23144 (Nov 2026), code and weights out (pi4/repo), CC BY-NC 4.0 for code and weights.

What it does

One feed-forward model, about 0.5B, for depth, camera, metric scale, 2D and 3D point tracks and moving-object masks from any set of images. Shared DINOv3 encoder, two looped decoders (frame and cross-view attention, as VGGT and pi3; weights shared across loop steps, as Deja View). Geometry branch 343M, trained first; then frozen while the motion branch is trained (method, Training Objectives).

How the motion is made (method, sec:method-motion)

- The motion decoder is conditioned on detached geometry features by spatial AdaLN.
- The tracking head is CoWTracker's iterative warping head: 2D correspondences from a query view to each view, with visibility and confidence.
- 3D tracks are not regressed: the 2D match is lifted by sampling the target view's metric point map. So a point hidden in a frame has no 3D position of its own.
- Moving-object mask head: motion readout plus a frozen SAM 2 encoder, labels by sequence-level object motion. One mask per pixel, no instances, no rigid moves.

Key numbers

- Video depth, Table 2 (tables/geometry_results.tex, sequence scale and shift), AbsRel Sintel / Bonn / KITTI: Pi4 0.160 / 0.043 / 0.036; Pi3X 0.189 / 0.038 / 0.034; Pi3 0.211 / 0.044 / 0.037; VGGT-Omega 0.201 / 0.117 / 0.049; DA3-Giant 1.1 0.210 / 0.048 / 0.053; DVLT (117M) 0.211 / 0.045 / 0.060. Sintel ATE: Pi4 0.032, Pi3 0.073, VGGT-Omega 0.092, DA3 0.105.
- Tracking, tables/tracking_evaluation_results.tex, Track4World protocol (its subsets of ADT, PointOdyssey, PStudio; 16 and 50 frames averaged), 3D APD / AJ on ADT: ARROW 77.95 / 71.76, Pi4 72.90 / 66.30, CoWTracker + VGGT-Omega 70.76 / 65.05, TAPIP3D + VGGT-Omega 70.32 / 63.50, Track4World 65.78 / 60.28, MoSE3 64.64 / 59.07. Not the official TAPVid-3D protocol.
- Multiview Kubric (4 cameras, 24 steps), 3D APD: ARROW 69.40, Pi4 65.67, TAPIP3D 64.72, MoSE3 54.87.

For our design

The light frozen geometry pick of question 5. Its motion branch is per pixel and visible only: no objects, no rigid moves, no hidden points. Limitations name camera-object motion confusion on weak backgrounds.

The geometry loop (method; repo pi4/models/decoder.py, layers.py)

- One frame block and one global block (1024 dim, 16 heads), the same weights at every step, 16 steps at test, then a readout block; 5 register tokens. Heads read only the final state.
- Each step has time gates s = 1 + MLP(γ(t_k), γ(t_{k+1})): three channel scales, on the attention residual, the MLP residual and the whole state.
- "The geometry loop count L is sampled between 8 and 16 during training" (method); test uses 16. Motion loop fixed at 8.
- The step encoding is a fixed buffer; we checked on the weights (max error 6e-8) that it is γ(t) = [cos(t f), sin(t f)], f = 10000^(-i/32), i < 32, with t_k = k/(L-1) and next t = min(k+1, L-1)/(L-1). So any L in 8 to 16 can be run by rebuilding the buffer; only the MLP is learned. The grid ends at (1, 1), unlike DVLT's k/K.
- Why looped (design_lessons): looped and plain stacks are alike early, the looped one wins later in training; the step signal cuts local point loss 2.8% and camera loss 10.2% against a looped stack without it. The 16 distinct layers ablation is DVLT's (dvlt/summary.md), not Pi4's.

Training recipe (training_data, design_lessons, tables/training_mixture.tex)

- 64 A800, about 300K geometry updates in stages; then about 100K motion updates with geometry frozen.
- AdamW, BF16, cosine decay; base lr 1.5e-5, encoder 2e-6 (final stage). No warmup and no gradient clipping stated.
- Final stage: long side 512, varying aspect, up to 64 images per GPU, no gradient accumulation. Views per sample: single images, 2 to 24 (most of the mass), 32, 48 or 64; ⌊64/K⌋ samples per GPU. Lens augmentation (barrel, fisheye, pincushion).
- Data: MOVi-E and MOVi-F 0.12% each of the geometry mixture (4.34% each of motion); Kubric 0.12%; GameRealm 4.50%; OmniWorld 8.28%.
- Encoder lr: 1e-4 faster early but worse later; 1e-5 beats freezing (local point loss -8.1%, camera -4.5%).

- Order: DINOv3 start; encoder, looped decoder and the point, camera and patch-matching heads together; then refiner, metric scale and Internet video, each stage from the last one's weights; then motion on frozen geometry; confidence last. Training code is not out (the repo is inference only).
- Why the output is split into rays, depth, camera and one scale (method, Output Factorization): "allowing local geometry to be learned without requiring global placement to be equally accurate".
- Patch matching is there "to support learning at initialization, when relative-pose optimization is difficult".
- Encoder layers 11 and 17 together beat the final layer; lens augmentation on 60% of sequences, the same over all frames.
- Motion: conditioning the motion decoder on geometry features lowers 2D error by 7.17 px, 8.10 px on wide baselines. Training mix 70.2% tracking, 19.8% static geometry, 10% real masks.

Losses (method, Training Objectives)

- Points: local points normalised by the sequence mean norm, scale aligned by ROE (no shift), depth-weighted L1 with a bounded inverse-depth weight; point-gradient matching (PGM); a relative-point loss (points moved into every other camera, seen or not; weight x10 gives point -5.4%, camera -2.3%); cross-view consistency; ray loss L1 on (rx, ry) against true intrinsics; patch-matching NLL; metric scale squared error on log(1+m). Coarse and refined points both supervised.
- Camera: rotation angle plus L1 translation over all distinct camera pairs (relative poses, no reference frame); reference-free beats reference-frame regression. The point scale is stop-gradient on the camera translation path: camera loss -10.9%, points +0.2%.

The sparse refiner (method, Sparse geometry refinement; repo pi4/models/refiner.py)

- "Following MoGe3": a sparse 3D U-Net on (row, column, round(256 log depth)), 3 rounds, each a change of log depth with the rays kept. Fed by the geometry decoder's features. One view at a time, no step across views. Runs at inference too.
- Trained with the point losses averaged over the rounds, beside the same losses on the coarse points; "reliable dense geometry" only.
- The released MoGe-3 refiner put on their convolutional head's points with no training, its image features zeros or noise, still straightens thin things (pictures only), while point error rises 8.77% and 7.47% (design_lessons). So the shape comes from the 3D step, and the features keep it in the right place.

Adding heads

New heads (motion, confidence) are trained with the geometry frozen. Nothing on fine-tuning the geometry with a new head.

How much was read

TeX: method, tables/geometry_results.tex, tables/tracking_evaluation_results.tex, tracking_evaluation, limitations (17 Dec 2026). README licence table. 22 Dec 2026: design_lessons, training_data, tables/training_mixture.tex, the loss part of method; repo pi4/models/decoder.py and layers.py; the gate buffers checked on the released weights on omen. 26 Dec 2026: the refiner in method, design_lessons and refiner.py. 27 Dec 2026: method, training_data and design_lessons whole.
