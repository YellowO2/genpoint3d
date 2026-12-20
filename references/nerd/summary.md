# NeRD (static-scene note)

Source: arXiv 2508.15755, TeX in source/. Code: github.com/NVlabs/neural-robot-dynamics.

The static scene is never an input to the network. The engine (Warp) runs its own collision detection per chosen contact point and passes point, normal and distance, zeroed past a threshold; the learned transformer (history 10) replaces only the solver. Generalises to a random planar ground (double pendulum, 7 ground setups, max mean joint error 0.056 rad after 100 steps). Real cube toss: 0.018 m against hand-tuned Warp 0.036 m.
