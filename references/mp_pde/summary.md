# Message Passing Neural PDE Solvers (2202.03376)

Read only for the pushforward trick and temporal bundling (training section, Fig gradient-flow, Algorithm in appendix, ablation Fig survival-times-pushforward).

Pushforward trick: a one-step model sees its own errors at test time, a distribution shift. Add L_stability = loss of A(u_k + eps) against u_{k+1}, with u_k + eps = A(u_{k-1}), the model's own previous output. Implemented by unrolling 2 steps and back-propagating only through the last, first step with gradient cut. Total loss is one-step plus stability. Text: not back-propagating through the first step is faster and more stable, so the perturbations stay large.

Temporal bundling: predict K steps at once from the last K.

Ablation (E1, survival time): pushforward gives far higher survival times than none; Gaussian noise (sigma 0.01) appears worse than none (stable but less accurate); pushforward with gradients through the first step is worse than cut. Numbers are in the figure only.

Cost: about 1M parameters, 6 message-passing layers, hidden 128, 12-24 h on one RTX 2080 Ti; one 250-step unroll takes 0.09 s. E1 accumulated error FNO-RNN 11.9 to FNO-PF 0.54 at n_x 100 (Table unseen_equations).

For our design: the standard way to train multi-step stability without full backprop through time; compare with GNS noise injection.
