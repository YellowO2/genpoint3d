# Resampling Forcing (resforce)

## What it does
Trains a video AR model on its own errors without a self-rollout loss. The ground-truth frame is noised to an intermediate time t_s, the online model finishes the denoising under no_grad, and the result replaces the history in the teacher-forced pass.

## Key numbers
- Method: Alg 1, the resampling runs frame by frame (autoregressive) under no_grad, then one parallel pass pred = v(z, x_hat, t, c).
- Gradients: none through the resampled history.
- Cost: one extra sequential no_grad pass plus one parallel step. Exact ratio not stated.
- Ablation: parallel resampling is worse than autoregressive resampling, 88.01 vs 90.46 temporal quality.

## For our design
Same family as our post-training (detached rollout, then parallel step). The ablation says the sequential own-rollout is worth its cost over a parallel shortcut.

## How much was read
Method, training settings, ablation table from TeX. Not read: the rest of the experiments.
