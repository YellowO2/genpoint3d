# MeshGraphNets (2010.03409)

Read only for history and noise (appendix: Training Noise, Table tab:noise_params; results hyperparameter paragraph).

History: best with the shortest history, h = 1 for cloth (to get velocity), h = 0 otherwise; extra history overfits. Text: differs from GNS (h = 2..5). Fig comparisons (d) FlagDynamic.

Noise: same as GNS. Added to the latest value, std scanned on a log scale (two values per decade) around the one-step error; targets adjusted so the decoder corrects the noise (first-order systems). With h > 1 noise is a random walk with per-step variance so the last step matches the target. Scales (Table tab:noise_params): FlagSimple pos 1e-3, FlagDynamic 3e-3, SphereDynamic 1e-3, DeformingPlate 3e-3 (batch 2), CylinderFlow momentum 2e-2, Airfoil momentum 10 and density 1e-2.

Training: only the next step supervised; noise gives rollout robustness. 10M steps, Adam, lr 1e-4 to 1e-6 over 5M, one V100. 15 message-passing steps is the trade-off found; more helps.

For our design: GNS used long history, MGN found short history better, so history length is dataset dependent; test C=1 vs 2 ourselves.
