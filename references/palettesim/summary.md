PaletteSim, arXiv 2611.38697 (Nov 2026). TeX read: method, problem definition, experiments (Table rollout-surface, system identification), related work.

What it does: a learned simulator for robots and rigid objects. Each call computes free motion in code (object accelerations from rigid-body dynamics with gravity, robots by ABA), then an SO(3)-equivariant GNN adds a correction to anchor points (8 corners for a box), and Kabsch fits each object's pose to its anchors. Mass, friction, restitution are inputs; a 2-D engine latent z is added to each body's features and changes the contact response.

Key numbers
- Table rollout-surface, mean surface error over 1.2 s, MOVi-A / MOVi-B: PaletteSim domain-specific 31.07 / 32.60 cm; RigidFormer 37.32 / 33.55; SDF-Sim 34.41 / 32.67; w/o free motion 70.14 / 48.15; GNN replaced by a transformer over the whole scene 70.77 / 63.67.
- System identification (Sec. sysid): properties and one shared z per task fitted by CEM, 80 iterations, 640 candidates, network frozen; on ContactNets box tosses (400 fit, 85 held out) lowest held-out loss against MJWarp, PhysX, NeRD, SDF-Sim (figure only); fitting z with the properties lowers loss 8.1% on box tosses, 20.4% on G1 walking.
- Quote: "fits physical parameters and the engine latent directly to measured trajectories while keeping the pretrained network fixed" (related work).

For our design: the same split as our constant speed plus a learned fix, with gravity and spin in the coded part, properties as inputs, and properties fitted afterwards by sampling, not by gradient. It starts from true states, not video; no noise test.

Code: project page dongwon-son.github.io/palettesim, repo not checked.
