# PlaNet (Learning Latent Dynamics for Planning)

Source: Hafner et al., arXiv 1811.04551, ICML 2019. TeX in planet/source/.

What it does

Latent world model (RSSM: a GRU path plus a stochastic state) trained from pixels, used to plan with CEM in latent space. The prior is trained by a one-step KL to the posterior.

Key numbers

- Training batch 50 sequences, length 50, 3 free nats on the KL, GRU 200, 30-dim Gaussian state, planning horizon H=12 (appendix hyperparameters).
- Prior training signal is the ELBO: reconstruction plus KL(posterior || prior) at each step. No frame is masked; the posterior always sees the image (Sec. model).
- Latent overshooting (Sec. overshooting): predicts d steps ahead from the latent only, KL averaged over d=1..D with weights beta_d, posteriors stop-gradiented for d>1. Costs D prior rollouts per start state, so it is sequential in d.
- Appendix figure score_overshooting (5 seeds, figure only, no table): overshooting helps the deterministic RNN, slightly hurts RSSM. The final agent does not use it.
- Fig score_model: deterministic and stochastic parts are both needed.

Quotes

- Overshooting "regularizes" multi-step prediction (Sec. overshooting), paraphrased; no strong claim for RSSM.

For our design

The one-step KL is enough to make planning work in PlaNet, and the multi-step version gave no gain for the RSSM. For our guess (prior) the lesson is weak: the evidence says one-step training is the standard, and its test of multi-step training is a negative result. Training stays parallel over time for the one-step KL (all posterior states are known).

How much was read

Method, overshooting, experiments and appendix TeX (13 Dec 2026). Appendix overshooting result is a figure only.
