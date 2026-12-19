# DiffMOT (2403.02075, CVPR 2024), D2MP

What it does: replaces the Kalman filter in a ByteTrack-style tracker with a one-step decoupled diffusion motion predictor (D2MP). Input: last n=5 boxes, each (x,y,w,h, dx,dy,dw,dh), 2D image boxes, no image. Output: the box motion (dx,dy,dw,dh) to the next frame, sampled from noise in one step.

Architecture (method.tex): 6 MHSA layers with a 512-d class token as condition embedding, then fusion layers (scale and shift from the condition) and an MLP giving c, the data-to-zero term; mean = ((t-dt)/t) M_t - (dt/t) c. Smooth L1 on c. Parameters not stated in the TeX (TrackSSM table lists DiffMOT about 2.4M).
Training (exp.tex): trajectory segments only, Adam 1e-4, 800 epochs, batch 2048, 4 RTX 3090; time not stated. Detector YOLOX.
Code: diffmot.github.io page in the TeX (repo Kudo/DiffMOT not checked for licence).

Numbers:
- DanceTrack val, motion model swapped, same detector (Tab. T5): IoU only 44.7 HOTA, Kalman 46.8, LSTM 51.2, Transformer 54.6, D2MP 55.7 (AssA 31.3 to 39.5).
- Abstract v2: DanceTrack test 62.3 HOTA, SportsMOT 76.2; 22.7 FPS.
- History length (Tab. T6): best at n=5; shorter and longer both worse.
- Sampling: one step beats a two-branch version by 11.2 HOTA; 20 steps of the two-branch version reach 54.6 at 7.5 FPS.

For us: the gain is on dancers and sports (non-linear, 2D image boxes at video rate, small steps). Never tested on jumps over several box widths, nor 3D, nor hidden. Only class token plus 5 steps of own history, no scene context, so it cannot know a floor is below a falling body. Generative sampling gives a distribution, usable for forecasting, but here one step only.
Read: method.tex, exp.tex ablations, not appendix.
