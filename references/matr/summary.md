# MATR, Motion-Aware Transformer (2509.21715, CVPR 2026 template)

What it does: query-based tracker (MOTR family). Replaces MOTR's query update (QIM) by a deformable transformer decoder that moves each track query to the current frame's encoder memory and is supervised directly to predict the box [x,y,w,h] there (L1 loss over a clip of S frames). Image features in the loop, not only box history.
Parameters: plus 1M and 5 percent FLOPs over MOTR (about 42M total); MOTRv2/v3 over 2x. Training: 8 A5000, 20 epochs DanceTrack, 13 SportsMOT, clips with random frame gaps 1 to 10. Code: none found in the TeX.

Numbers (Tab. ablation_study_comp, DanceTrack val, 5 epochs): MOTR 54.2 HOTA, baseline improvements 58.8, plus MAT 63.6 (AssA 40.2 to 52.7). Abstract: DanceTrack test +9 HOTA over MOTR, 71.3 with extra data; SportsMOT 72.2; BDD100k 54.7 mTETA. Inference: a track below confidence 0.5 is kept 25 frames as inactive (occlusion).
Hint: L1 chosen over IoU losses because boxes with no overlap give no IoU gradient, relevant for fast motion.

For us: the motion is learned inside the tracker from the current image (look and predict together), nearer to our predictor-plus-refiner than box-history models. The gain is against the MOTR query update, not against Kalman, so it does not measure the Kalman gap.
Read: abstract, method, ablation; not all tables.
