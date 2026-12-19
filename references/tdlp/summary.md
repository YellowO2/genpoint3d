TDLP, Track-Detection Link Prediction (arXiv 2512.22105, Dec 2025). Online tracking-by-detection with a learned association: a transformer scores every track-detection pair as a link probability, Hungarian on the scores. DanceTrack test HOTA 70.1 (AssA 59.6) with pose and appearance cues, 67.8 (AssA 56.1) from boxes alone; SportsMOT test beats CAMELTrack by 1.5 HOTA (about 81.9 per ARC-SORT's table).

What is learned, input
- Input per track: its last L boxes (x, y, w, h, conf), min-max normalised per frame to [0,1], plus first differences (velocity) over the gap to the last observation (Sec Architecture, feature extraction). Detections: the current box only. Optional pose keypoints and ReID features.
- Static MLP plus motion MLP, then a 4-layer 8-head temporal transformer per cue (512-d, reversed positional encoding), cues summed, then an object-interaction transformer over all tracks and detections together (1024-d), then a 2-layer MLP on [z_trk, z_det, |z_trk - z_det|] giving a link probability. Loss: weighted BCE, positive weight 10, only the last clip frame supervised (Sec 3, Appendix Implementation).

Far-from-prediction
- No motion gate, no Kalman, no IoU. Any pair may match if the learned probability passes theta_link, which is tiny: 0.015 DanceTrack, 0.01 SportsMOT (Appendix, hyper-parameters). Lost tracks kept T_lost 50 frames (150 SportsMOT), new track after 3 associations and conf 0.9 on DanceTrack.
- The frame-wise min-max normalisation and the interaction encoder let a track compare its history to all detections at once, so a far jump is allowed if the history and the crowd layout make it the best link.

Cost
- Association only: 240 FPS (bbox) and 34 FPS (full) DanceTrack; end to end 9.5 FPS (bbox) and 4.3 FPS (full, including YOLOX 9.9 FPS, keypoints, appearance) on a consumer GPU (Tables runtime_breakdown). Link head 0.5 to 1.5M parameters; whole model parameter count not stated; CAMELTrack is 42.6M with the same widths.
- Training: pretrain each cue, then 10 epochs multimodal fine-tune, AdamW, DanceTrack clips of 50 frames (150 for SportsMOT). Training time and GPU count not stated. Data: the benchmark's own train split (no extra data). Detector: public YOLOX.

Against a hand rule (Table components ablation, val)
- Same architecture with a contrastive head (CTDP) instead of link prediction: DanceTrack box-only 56.7, multimodal 62.3, versus TDLP 62.1 and 65.4. Without the geometric transform 51.0 and 60.1. SportsMOT box-only 71.8 vs 80.4.
- Against heuristic trackers: TDLP-bbox 67.8 beats Deep OC-SORT 61.3, DeepMoveSORT 63.0, Hybrid-SORT 65.7, which all use appearance (Table results_test_dancetrack). Interaction encoder ablation: none 61.86, full 65.99 HOTA (val). End-to-end MOTIP 67.5 and MeMOTR 68.5 are below TDLP in the same table.
- Weak spot: MOT17 below CAMELTrack by 1.8 HOTA, blamed on small training data and no val split (Appendix additional results).

For our design
- A learned link score over box history plus all other objects in the scene works with no motion gate; the tiny threshold shows the score is trusted over geometry. Needs only boxes, and trains on pre-made detections with no images.
- Not tested at large per-frame jumps; DanceTrack motion is small in pixels per frame.

Read: Methodology, Experiments, ablations, Appendix implementation and runtime, from main.tex. Code not checked.
