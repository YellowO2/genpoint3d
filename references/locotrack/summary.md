# LocoTrack (arXiv 2407.15420, ECCV 2024)

Offline tracker (whole video at once). Query feature is bilinearly sampled at the query point on 3 ResNet18 levels; global 2D correlation gives the initial track by soft-argmax; then K=4 iterations of local 4D correlation (7x7 around the track times 7x7 around the query) encoded by convs, then a 3-layer transformer over time that predicts residuals for position and occlusion.

Key numbers
- Table computation (RTX 3090, 24 frames): LocoTrack-S 0.04 s for 1 to 10 points, 0.17 s for 1e3, 1.44 s for 1e4; 7,244 points/s; 8.2M params (B: 11.5M, 4,359 points/s). TAPIR 2,097 points/s, CoTracker 1,147 points/s, 45.5M params.
- Table correlation_size (DAVIS AJ): local 2D 7x7 65.0; 3x3x7x7 67.2; 7x7x7x7 (ours) 67.8.
- Figure iterations: one iteration already beats TAPIR, about 9x faster than TAPIR with 1 iteration (numbers only in a figure PDF).
- Table main_result strided, 256x256: DAVIS AJ 66.9 (S) / 67.8 (B).

Quotes
- Sec 3.1: "we sample a query feature vector F^l(q) at position q from F^l using linear interpolation for each level"
- Sec 4 implementation: "The number of iterations (K) is set to 4." and "N_S=3 Transformer layers"
- Sec 4.3 efficiency: "our model can process 10^4 points in approximately one second"

Read: method, experiments, computation and correlation tables, supplementary encoder config. Not read: iteration figure values, full baseline tables.
