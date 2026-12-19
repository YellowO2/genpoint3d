CAMELTrack (arXiv 2505.01257, 2025). Online tracking-by-detection where the whole association step is one trained transformer (CAMEL) that turns each tracklet and detection into an embedding; cost is the Euclidean distance, Hungarian, threshold. Replaces the SORT line's tracklet representation, feature fusion and multi-stage matching. DanceTrack test HOTA 66.1 (AssA 54.0) in this arXiv table; 69.3 with pose keypoints as quoted by ARC-SORT and TDLP. SportsMOT test 80.4 HOTA, AssA 72.8 (tables sota_dancetrack, sota_sportsmot).

What is learned, input
- Input: per detection a box plus confidence, a ReID embedding (BPBReID), optional RTMPose keypoints. Each tracklet keeps a bank of its last W=50 detections' cues (Sec 4.1).
- Temporal Encoder per cue (CLS token over the bank, sinusoidal encoding of age), then GAFFE: cue tokens projected and summed, then self-attention across all N+M objects, so each object is embedded knowing the others (Sec 4.2).
- Trained on pre-computed detections only, no images: association-centric training samples a frame, takes its detections with tracklets from earlier frames, 32 pairs per sample, cross-video sampling, augmentations for occlusion, re-entry and noisy features (Sec 4.3).

Far-from-prediction
- No Kalman gate and no IoU gate. Matching is by embedding distance only, with a similarity threshold 0.1 on DanceTrack and SportsMOT (Supp, hyper-parameters). The box cue is one input among others, so a far-landed object is kept by appearance, keypoints and the group context. Detection threshold 0.4, init confidence 0.9 on DanceTrack.

Cost
- 42.6M parameters (4-layer 8-head TE and GAFFE); 10 epochs; about 1 hour on one consumer GPU (Sec 5.1). Pipeline 13 FPS on MOT17: YOLOX 24.4 ms, RTMPose 16.8 ms, BPBReID 16 ms, CAMEL 18 ms. Training data: each benchmark's own train split. Online.

Against a hand rule (Table main_ablation_study, val)
- DanceTrack HOTA: appearance EMA alone 49.9; box with Kalman prediction alone 54.3; EMA plus KF hand-fused 54.3; the same cues through GAFFE 56.5; TE on appearance plus box 62.4; plus keypoints 65.1; without augmentation 61.0. Oracle feature fusion 69.8, oracle association 86.1.
- SportsMOT val: EMA plus KF 75.8, learned 81.9.
- Vs end-to-end in its test table: MOTIP 67.5, DiffMOT 62.3, CAMELTrack 66.1 on DanceTrack; MOTIP 71.9 vs CAMELTrack 80.4 on SportsMOT.

For our design
- The cheap learned part is association on stored per-object cues, trainable in one hour from cached detections; the learned box cue (KF-predicted box through TE) already beats EMA appearance on DanceTrack val (54.7 vs 52.4). Largest gain is group context via GAFFE.

Read: Methodology, implementation details, ablation table, supplementary hyper-parameters, from the TeX. Code not checked.
