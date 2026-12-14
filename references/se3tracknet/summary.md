# se(3)-TrackNet (2021): perturbed-GT previous pose

What it does: predicts relative pose from observation and a render at the previous pose.

Training: previous pose is the GT pose perturbed by a relative transform sampled Gaussian, sigma_t 2 cm, sigma_w 15 degrees. 200k pairs, 300 epochs, L2 loss on w and t. Synthetic only. No own-prediction training.

For our design: this is our pre-training form (true previous plus noise). Drift from own outputs is not trained.

Read: approach and experiments TeX only.
