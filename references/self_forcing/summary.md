# Self Forcing

Source: Huang et al., arXiv 2506.08009. TeX in self_forcing/source/.

What it does

Autoregressive video diffusion trained on its own rollout (sequential, KV cache, gradient truncation, a random denoising step) with a video-level distribution matching loss, to close the gap between training on true context and testing on own output.

Key numbers

- Ablation (Table ablation, VBench total), chunk-wise: DF 82.95, TF 83.58, DF+DMD 82.76, TF+DMD 82.32, Self Forcing 84.31 / 84.07 / 83.88 (three loss variants). Frame-wise: DF 77.24, TF 80.34, DF+DMD 80.56, TF+DMD 78.12, Self Forcing 84.26 / 83.54 / 83.27.
- Main table: 84.31 at 17.0 FPS.
- Cost: per-iteration time is comparable to teacher forcing and Diffusion Forcing; about 1.5 hours on 64 H100 GPUs; a 4-step model, chunks of 3 latent frames.
- Discussion: suggests parallel pre-training then sequential post-training with own rollout.

For our design

This matches our plan: parallel teacher-forced training first, then post-training on the own rollout. The gain from own rollout is large frame-wise (77 to 84 over DF, 80 to 84 over TF) and small chunk-wise (about 1 point). The cost is sequential rollout, but it was no slower per iteration than TF or DF here because truncated gradients and the KV cache.

How much was read

main.tex and tables/implement_details (13 Dec 2026).
