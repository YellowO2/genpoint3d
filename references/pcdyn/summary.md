# 3D Point World Models (3DPWM)

Source: arXiv 2607.00148, Peri et al. Webpage pvskand.github.io/3dpwm.

What it does

A robot world model in 3D points that first completes each object's partial point cloud, then learns action-conditioned dynamics on the completed scene.

Key numbers

- Training on longer rollouts helps: Chamfer at horizon 3 / 5 / 10 / 15, PickYCB 0.161 / 0.117 / 0.044 / 0.028 (Table ablation).

Quotes

- "first completing partial point clouds and then learning action-conditioned dynamics" (abstract)

For our design

Supports giving the physics part the completed shape, not only the seen side, and training it on its own long rollouts. Robot tabletop scenes, fixed cameras.

How much was read

TeX: abstract, ablations section. Not read: method details, main experiments.
