HopNet (arXiv 2411.11467, NeurIPS-style TeX read for method, results, generalization, ablation, code)

What it does: message passing on a combinatorial complex (nodes, edges, mesh triangles, contacts, objects) with Newton-ordered messages. Input is meshes with a 2-state history (finite-difference velocities), output per-node and per-object accelerations. Needs explicit mass and friction for counterfactuals. Trained on MOVi-spheres, A, B. Tests on MOVi-C out of distribution: 0.104 m, 6.56 deg (model trained on spheres), 50-step rollout. A model with 74 percent fewer parameters was tested. Results are in figures at T = 50, with 25 to 100 in the appendix.

Code: https://github.com/AmauryWEI/hopnet (PyTorch, TopoNetX). Data on Zenodo 15800434. Licence and weights not checked. Noise robustness not tested.

For our design: needs meshes, not partly seen shapes.
