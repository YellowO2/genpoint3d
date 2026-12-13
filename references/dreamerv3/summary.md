# DreamerV3 (Mastering Diverse Domains through World Models)

Source: Hafner et al., arXiv 2301.04104. TeX in dreamerv3/source/.

What it does

RSSM world model; the policy is trained on imagined rollouts from replayed posterior states. The prior is trained by a one-step KL with balancing and free bits.

Key numbers

- Loss weights: dynamics KL 1.0 (posterior stop-gradiented, so only the prior learns), representation KL 0.1 (prior stop-gradiented), free bits 1 nat (Sec. algorithm, Eq. KL balancing).
- Batch 16 sequences of length 64, imagination horizon 15, model learning rate 4e-5 (tables/hparams).
- Open-loop video prediction: 5 context frames, then 45 predicted with no image (Fig. openl). The prior is only ever trained one step, yet is used for 45 steps.
- Ablations (Fig. ablations, 14 tasks, figure only): the KL objective (balancing and free bits) is the most important robustness technique of those ablated. No overshooting or multi-step loss is used.

For our design

Standard recipe: a one-step prior loss with the posterior as the target, a larger weight on training the prior than the posterior, and imagination only for the policy. No hidden-frame masking in training. Long open-loop forecasts come from the one-step prior, not from a multi-step loss. Parallel over time in training.

How much was read

Algorithm, experiments, supplement and hyperparameter tables (13 Dec 2026). Ablations are figures only.
