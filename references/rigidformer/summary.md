# RigidFormer

Source: arXiv 2605.09196 (NeurIPS 2026), Dou, Guo, Wu, Roble, Stuyck, Matusik (MIT, Meta). Code promised on publication.

What it does

A learned simulator of many rigid bodies in contact, from points, no mesh. One token per object, a transformer over objects, a few anchor points per object get an acceleration, Verlet moves them, and a differentiable Kabsch fit turns the anchors into one rigid motion for all the object's points.

Key numbers

- MOVi-B (Kubric, 240 fps) at 100 frames: position RMSE 0.108 m, orientation 12.65 deg; HopNet 0.176 / 17.91, FIGNet 0.516 / 24.96 (Table 1).
- The Kabsch fit inside the network, with gradient through it, lowers 100-step error 0.169 to 0.161 (step 1), 0.146 to 0.136 (step 5) (ablation, Sec. 4).
- One depth camera, each object only its seen side (appendix I, Table "partial"): MOVi-B 100 frames 0.108 full, 0.142 seen side only, 0.129 seen side plus a completion network; spheres 0.078 full, 0.184 seen side, 0.083 completed. Completing the back matters most for round things.
- Input per point: distance to the nearest point of another object or the ground, speed from two frames, offset from the first frame, and mass, friction, restitution of its object (Sec. 3.1).

Quotes

- "This projection enforces rigidity by construction and improves long-horizon rollout stability." (Sec. 3.2)
- "contact is discontinuous and errors compound over long horizons" (abstract)

For our design

The clearest case of physics inside the model with the engine's tools as layers: gravity-free learned accelerations, Verlet (code), rigid fit (code, with gradient), distance between bodies (code) as input. It shows a learned physics part can take seen-side points and still play contacts, and that the back of a body (shape prior) helps it. It starts from the true state of the first frames, not from video, and is scored on object centres, not on points.

How much was read

TeX: abstract, method, experiments (Tables 1, 2, ablations, partial clouds), appendix I. Not read: other appendices, runtime.
