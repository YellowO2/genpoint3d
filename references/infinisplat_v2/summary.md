# InfiniSplat v2 (2026, 2610.20341): a learnt refiner of Gaussians

Only the refiner was read (method, appendix on its training, its ablation table).

- Starts: the first network's own output, no noise.
- Rounds: 1 to 3 at random in training, 3 at test; one shared network with a small memory carried on.
- Gradient: cut through the feedback and through the Gaussians from round to round, passed through the memory.
- Loss after every round, weight .9^(K-k).
- Fed: the gradient of the picture error for each Gaussian, with the picture notes.
- Changes kept small with tanh (.1 opacity, .25 turn, 1.0 colour); places are never changed.

ETH3D, three rounds: no refiner 16.96 dB, plain Adam 16.99, learnt 17.61. No one-shot network of the same size was compared.
