# AReaL: asynchronous RL for reasoning models (2505.24298)

Read method (staleness-aware training, decoupled PPO) and the staleness ablation (Section experiment, Table staleness-eval-score). No code.

Rollouts are generated continuously with older weights; eta = maximum allowed staleness in policy versions (training steps) per batch. Decoupled PPO objective: importance ratio against the behaviour policy, clipping around a recent proximal policy. Gradients are never through the rollouts (policy gradient on sampled tokens).
Numbers (1.5B math, 250 steps, oracle eta=0): AIME24 42.0; with decoupled objective eta=1, 2, 4, 8: 42.1, 41.8, 42.2, 41.0; eta=16 38.7; unbounded 36.9. Without decoupled objective eta=4 collapses to 23.3. Same pattern on AIME25, AMC23, MATH500 (MATH500 stays within 1 point up to eta=16).
Quote: "moderate staleness (e.g., eta <= 8) has minimal impact on final performance".
Speed: staleness control gives over 2x faster training.

For us: reusing a rollout for up to about 8 optimizer steps is safe in LLM RL, but only with a proximal/importance correction; without it even 4 steps hurt. Our setting has no policy gradient, so staleness means the own-pose starts come from an older model; same scale (several steps) is a plausible refresh period, to be tested.
