# Diffusion Forcing

Source: Chen et al., arXiv 2407.01392, NeurIPS 2024. TeX in diffusion_forcing/source/.

What it does

A causal sequence model trained with an independent noise level per token. Noise level 0 acts as seeing the observation (posterior update), full noise acts as seeing nothing (prior). The same model does next-token forecasting, long rollout and full-sequence generation.

Key numbers

- Training loss (Sec. method): each token t gets its own noise level k_t sampled independently; the model denoises all tokens in parallel with a causal mask. Training is parallel over time with no rollout.
- Theorem 1 (Sec. method): the loss is a bound on the likelihood of all subsequences.
- Maze planning table: Diffusion Forcing 141.7 / 146.2 against Diffuser 119.5 / 129.4 (experiment).
- Robot with occlusion: 76% against 80% clean, and 48% for a next-frame baseline (experiment).
- Video: trained on 72 or 36 frames, rolled out to 180 and up to 1000 or 2000 frames beyond training length (experiment).
- Stabilization: a small noise on the fed-back context reduces drift (app_method). Overhead of per-token noise is negligible for a transformer after image pretraining (app_intuition).

Quotes

- The paper frames noise level as "partial masking" (Sec. method), paraphrased.

For our design

The cheapest way to teach a model to forecast with no observation while staying parallel: corrupt or mask the input per frame at random, so some frames are guessed from earlier ones. This is the same as the Gen-points random mask. Own-rollout is avoided; drift is handled by noise on the context instead.

How much was read

Method, experiment and appendix TeX (13 Dec 2026).
