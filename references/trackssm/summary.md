# TrackSSM (2409.00487)

What it does: a Mamba encoder over the last 5 steps of (x,y,w,h,dx,dy,dw,dh) plus a cascade of 6 Flow-SSM decoder layers that move the previous box step by step to the current one. Plugged into ByteTrack (called ByteSSM) in place of the Kalman filter. 2D image boxes, own history only.
Trained with a step-by-step linear (S2L) loss: each decoder layer is supervised on a linear interpolation between previous and current box.
Size: 5.1M parameters motion model (Tab. efficiency, 30.4M with detector). Training: Adam 1e-4, batch 2048, 120 epochs DanceTrack, 340 SportsMOT, 160 MOT17+MIX, 2 RTX 3090 (hours not stated).
Code and models: github.com/Xavier-Lin/TrackSSM (licence not checked).

Numbers (ablation:motion-compare, same detector and thresholds, test sets):
- DanceTrack HOTA: Kalman 47.1, DiffMOT 53.7, TrackSSM 53.8 (AssA 31.4 to 36.8).
- SportsMOT HOTA: Kalman 67.8, DiffMOT 80.9, TrackSSM 81.2 (AssA 57.2 to 70.7).
- MOT17 (walking people): Kalman 75.0, DiffMOT 73.9, TrackSSM 74.9. Kalman still wins on constant-speed motion.
- S2L training: +2.4 HOTA on DanceTrack val. History length 3 was best in their length test (3,5,10,20,40): nearer history matters most. Decoder layers 1,2,3,6,12 tried.

For us: same picture as DiffMOT, small model, trains in hours on 2 GPUs from boxes only, so a motion-only pretraining on simulated trajectories is cheap. The authors say Kalman is best when speed is constant; the learned model wins on abrupt changes.
Read: method, exp tables; not appendix.
