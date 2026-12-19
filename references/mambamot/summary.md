# MambaMOT / MambaTrack (2403.10826)

What it does: a Mamba (2 blocks, hidden 64, 0.2M parameters) predicts the next box from a tracklet of up to n boxes; trajectories sampled with random length 2..n, padded; loss GIoU plus MSE. Plugged into ByteTrack. MambaMOT+ adds tracklet merging from the hidden state (50 frames, 50 px).
Training: Adam 1e-4, 500 epochs, batch 32, one RTX 4080. Data: MOT17, DanceTrack, SportsMOT tracklets.
Code: not stated in the TeX.

Numbers: Tab. dancetrack-val, one model size (0.2M) for all, same detector and association:
IoU 44.7 HOTA, Kalman 47.8, MLP 48.7, RNN 50.0, LSTM 50.4, Transformer 51.8, Mamba 52.1 (AssA 31.0 to 35.1; MOTA about equal).
Test: +8.2 HOTA over ByteTrack on DanceTrack and on SportsMOT (text). 27.8 FPS.
Best 4 Mamba blocks in supp (52.1 vs 50.9 with more).

For us: the cleanest same-size comparison: every learned family beats Kalman by 1 to 4 points, Mamba only 0.3 above Transformer, so architecture matters less than learning from data. Trajectory sampling with short, padded histories handles tracks that just started.
Read: tables, method, exp, supp ablation.
