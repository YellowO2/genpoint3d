# FoundationPose

Source: NVlabs, CVPR 2024, arXiv 2312.08344, code NVlabs/FoundationPose (NVIDIA Source Code License, research only), weights out; training code and data generator not in the repo.

## What it does

6D pose of one novel rigid object from RGBD, given its mesh or about 16 posed reference images (then a neural SDF is fitted and turned into a mesh). Estimation: many poses are refined and ranked, the best kept. Tracking: each frame, render the object at the last pose, compare it with the frame's crop, output a pose update. One trained network for all objects, no fine-tuning.

## Tracking, step by step

- In (appendix, Pose Tracking): "the cropped current frame and the rendering using the previous pose". One render at that pose, no extra views.
- Crop (Sec. 3.3): centred on the object origin projected at the last pose; size is the projected object diameter times 1.2 (crop_ratio in the code). Render and frame use the same crop window, so a wrong position shows as an offset in the crop.
- Resolution: both resized to 160x160 (appendix). Each is 6 channels: RGB and an xyz map from depth, taken relative to the last pose's centre and divided by the object radius; points beyond 2 radii or with depth under 0.1 m are set to zero (h5_dataset.py, transform_depth_to_xyzmap). Real depth is eroded and bilateral-filtered first.
- Network (Sec. 3.3, refine_network.py): one shared CNN encodes render and crop (stride 4, 128 ch), the two maps are concatenated channel-wise, more ResNet blocks to 512 ch at stride 8 (20x20 = 400 tokens), position embedding, then two separate transformer encoder layers (512 dim, 4 heads), one for move, one for turn, each mean-pooled and linearly projected.
- Output: move dt in 3D in the camera frame (scaled by the radius), turn dR as axis-angle (tanh times a max angle, then exp) in the camera frame. Update: t+ = t + dt, R+ = dR R. "this disentangled representation removes the dependency on the updated orientation" (Sec. 3.3).
- Rounds: 1 in training, 5 for estimation, 1 for tracking (appendix); the demo script defaults to 2 for tracking. No ranking network in tracking, so about 32 Hz on an RTX 3090 (Sec. 4.5).
- Loss (Eq. 7): L2 on dt plus L2 on dR, both weights 1 (a norm, not squared). Refiner trained 50 epochs alone, then 5 epochs end to end with the selection network (suppl., Implementation). Training poses: ground truth perturbed by up to 2, 2, 5 cm (x, y, z) and 20 degrees.
- Ranking (estimation only): each pose's render-crop pair is encoded to a 512 vector, then self-attention across all K hypotheses gives the scores; trained by a pairwise margin loss, positives within 10 degrees of the truth (Sec. 3.4). Removing the cross-hypothesis attention costs 2.5 ADD (ablation).

## Training data

All synthetic (Sec. 3.1, appendix): Objaverse-LVIS (40K objects) and GSO, textures augmented by TexFusion with ChatGPT-written prompts, 70 to 90 objects dropped onto a platform with physics in Isaac Sim, path traced, objects 5 to 30 cm, cameras 0.2 to 3 m. About 600K scenes, 1.2M images; gains saturate near 1M images (Fig. 7). One week on 4 V100s.

## Wrong or hidden object

Nothing special. The tracker uses no mask after frame 1, no confidence and no lost-track test (estimater.py, track_one). Numbers are reported "no re-initialization" (Sec. 4.4). Occlusion is handled only by what the refiner learned from cluttered synthetic scenes. The paper's limits (appendix): it needs an outside 2D detector, and "false or missing detection frequently bottlenecks" estimation; it fails on textureless objects under heavy occlusion with few edges (Fig. 10).

## Numbers

YCB-Video tracking, AUC of ADD and ADD-S, RGBD, start from the true pose (tables/ycbv_tracking.tex, Table 4):

| Method | needs training on the object | re-init | ADD | ADD-S |
|---|---|---|---|---|
| DeepIM | yes | 290 times | 82.3 | 91.9 |
| se(3)-TrackNet | yes | no | 93.0 | 95.7 |
| PoseRBPF + SDF | yes | 2 | 87.5 | 95.2 |
| ICG | no, mesh | no | 86.4 | 96.5 |
| FoundationPose, mesh | no | no | 96.0 | 97.9 |
| FoundationPose, 16 reference images | no | no | 93.7 | 97.5 |

YCBInEOAT (robot manipulation video, 5 objects), all objects, model-based (Table 3):

| Method | start | ADD-S | ADD |
|---|---|---|---|
| se(3)-TrackNet | true | 95.53 | 92.66 |
| BundleTrack | true | 92.53 | 87.34 |
| BundleSDF | true | 93.77 | 86.95 |
| FoundationPose | true | 96.42 | 93.09 |
| FoundationPose | own estimate | 96.40 | 93.22 |

Ablation, YCB-Video, model-free (Table 5): full 91.52 / 97.40; no transformer 90.77 / 97.33; no cross-hypothesis ranking 89.05 / 96.67.

HO3D: not in this paper. Nothing we have read gives FoundationPose on HO3D.

## For our design

- Its tracker is the same loop as our "look": render the body at the predicted pose, crop the frame around it, output a turn and move in the camera frame. A working, simple recipe: one render, a pose-centred crop sized by the body's diameter, 160x160, RGB plus xyz relative to the body centre, one or two rounds, L2 on the update, trained on poses perturbed around the truth.
- It needs depth and a known shape. Our shapes are imagined, so the hidden side is guessed; how its refiner copes with a wrong shape is not tested in the paper (the 16-image setting is the nearest: 93.7 vs 96.0 ADD).
- It has no motion law and no hidden-object handling; its numbers start from the true pose, one object at a time. Our physics step would supply the predicted pose it starts from, and something must decide when not to trust the look (hidden or wrong body); the paper gives nothing for that.
- The estimation stage (many hypotheses, ranked jointly) is the paper's answer to a bad start, too slow per frame (1.3 s an object).

## From the code (13 Dec 2026)

- Crop (Utils.py, compute_crop_window_tf_batch, method box_3d): the object centre and 4 points at plus/minus radius in x and y, radius = mesh_diameter*crop_ratio/2, are projected; the window is a square centred on the projected centre, half-side = the largest pixel offset. crop_ratio is None in the config and set to 1.2 in predict_pose_refine.py. Fixed rule, nothing learned. Window edges are rounded to integer pixels. Resolution 160x160 (input_resize). Render and frame are warped with the same window (kornia warp_perspective; frame bilinear, xyz nearest).
- Input xyz (h5_dataset.py, transform_depth_to_xyzmap): camera-frame points minus the pose centre (still camera axes, no rotation by the pose), divided by mesh radius; invalid if depth under 0.1 or any |value| at least 2, set to 0. Not in the object's rotated frame.
- Output (predict_pose_refine.py, predict): trans_rep tracknet, normalize_xyz true: dt is the raw head output times mesh_diameter/2, no tanh. Rotation: axis_angle, tanh times rot_normalizer then so3_exp_map (6d also supported, rotation_6d_to_matrix). rot_normalizer and trans_normalizer come from the training data file and are not in the repo; the 20 degree perturbation of the paper is the likely value. Update (Utils.py, egocentric_delta_pose_to_pose): t_new = t + dt, R_new = dR @ R, so a camera-frame left multiply. The permute(0,2,1) on dR is a transpose, matching so3_exp_map convention.
- Network (refine_network.py): encodeA stride 4, 128 ch, BatchNorm (use_BN true), shared by render and crop; encodeAB to 512 ch at stride 8 (20x20 = 400 tokens). Positional encoding: fixed 1D sine/cosine (PositionalEmbedding, max_len 400, base 10000) added to the 400 flattened tokens, no 2D structure. Each head: one nn.TransformerEncoderLayer (d 512, 4 heads, ffn 512) then Linear, mean over tokens.
- Training config (training_config.py, TrainRefinerConfig): Adam, lr 1e-4, weight_decay 0, batch 64, loss_type l2, clip_grad_norm inf (no clip), warmup disabled, no decay schedule in the config; epoch_size 115200 and n_epochs 25 belong to the other config. The loss code is not in the repo.


## How much was read

TeX source: main.tex whole (method, experiments), suppl.tex whole, tables ycbv_tracking, ycbineoat, ablation; figures not opened. Code: estimater.py (register, track_one), learning/models/refine_network.py, learning/training/predict_pose_refine.py (predict, make_crop_data_batch), learning/datasets/h5_dataset.py (transform_depth_to_xyzmap), learning/training/training_config.py, run_demo.py, Utils.py (egocentric_delta_pose_to_pose, compute_crop_window_tf_batch). Score network not read.

Code paths (references/foundationpose/repo/): refiner network learning/models/refine_network.py; refiner inference, crop and update learning/training/predict_pose_refine.py; tracking loop estimater.py, FoundationPose.track_one, driven by run_demo.py.

For us, training settings: the LR schedule and EMA here are for the final run only; the design-stage runs keep a constant LR (README, "Which training settings ... belong to which runs").

Iterations (run_demo.py l.20-21): est_refine_iter 5 for the first frame, track_refine_iter 2 per frame in tracking (estimater.py track_one).

## Estimation: guesses and choice (18 Dec 2026, main.tex Sec 3.2 and 3.4, suppl. Implementation, estimater.py)

- Rotation (Sec 3.2): N_s icosphere views times N_i in-plane turns; suppl. says N_s=42, N_i=12 (504). The code: make_rotation_grid(min_n_views=40, inplane_step=60), i.e. icosphere subdivision 1 (42 vertices) times 6 turns = 252, then cluster_poses at 30 deg with the object's symmetries.
- Translation: one for all guesses, "the 3D point located at the median depth within the detected 2D bounding box" (Sec 3.2); code guess_translation: mask box centre pixel, median of valid masked depth.
- All guesses refined 5 rounds (suppl.), then scored once.
- Scorer: per guess, render vs frame crop at that guess's pose-conditioned crop (same RGB + xyz input as the refiner), shared CNN plus self-attention to a 512 vector; then self-attention across all K guesses, no position encoding, linear to K scores (Sec 3.4). Trained with a pose-conditioned triplet (margin) loss, alpha 0.1, positives only guesses within d = 10 deg of the truth, negatives all K (Eq. triplet, list_loss); InfoNCE was worse (ablation). K=5 in training; 25 epochs alone, then 5 end to end on refiner outputs.
- Timing (Sec 4.5): 1.3 s an object (refine 0.88 s, select 0.42 s); tracking about 32 Hz.
- Tracking: one guess (last pose), refined 1 round (paper) or 2 (demo), no scorer, no loss test, never re-runs register; "no re-initialization is applied ... in the case of tracking lost" (Sec 4.1).
