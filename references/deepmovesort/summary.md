# DeepMoveSORT (2407.00738, Engineering an Efficient Object Tracker for Non-Linear Motion)

What it does: BoT-SORT-style tracker with TransFilter, a transformer encoder over a buffered measurement history (last 1 to 2 s, a buffer rule that keeps measurements through occlusion), predicting several steps at once, plus a decoder that filters noise. Output a position (mean) in 2D; Huber loss on prediction and update. Plus heuristics (HVC, DT-IoU, ATCM) and ReID.
Parameters, training time, code: not found in a quick grep of main.tex (appendix not read).

Numbers (Tab. dancetrack_ablation, DanceTrack val, rest of tracker fixed): Kalman 57.4 HOTA, RNNFilter 61.2, TransFilter 62.2 (IDF1 59.0 to 65.3). Filter is worth 4.8 HOTA. Test: DanceTrack 63.0 HOTA, SportsMOT TransFilter 77.6, SoccerNet 62.5.
Same ordering as MeMoSORT (transformer above LSTM above Kalman).

For us: a history buffer that survives occlusion is a ready design for hidden bodies. Only 2D.
Read: abstract, method, benchmark and ablation tables.
