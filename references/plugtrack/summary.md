# PlugTrack (2511.13105)

What it does: blends a Kalman prediction and a learned predictor (TrackSSM or DiffMOT) with a small learned weight alpha in [0.3,0.7] per track and frame. A lightweight network (LSTM encoder, 2 layers, 128-d, 0.54M parameters; input 5-step tracklets) plus an uncertainty term from the Kalman filter's normalised innovation (NIS, window 3) sets alpha. Adam 1e-3, 220 epochs DanceTrack, batch 2048. Code: github.com/VisualScienceLab-KHU/PlugTrack.

Key number: on identical tracklets, Kalman gives the best IoU on 60.3 percent (MOT17) and 34 percent (DanceTrack, 1,700 of 5,000) of tracklets against DiffMOT and TrackSSM.
DanceTrack test (Tab. table2): TrackSSM 57.7, plus PlugTrack 59.2; DiffMOT 62.3, plus PlugTrack 63.3; Kalman trackers ByteTrack 47.3, OC-SORT 55.1, Hybrid-SORT 62.2. Domain transfer DanceTrack to MOT20 also improved.

For us: learned predictors lose on straight constant-speed stretches. Free flight between bounces is exactly that, so predict a residual on the constant-speed guess, or blend, rather than replace.
Read: intro, experiments, tables.
