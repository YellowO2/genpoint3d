# RigidFormer

Source: arXiv 2605.09196 (NeurIPS 2026), Dou, Guo, Wu, Roble, Stuyck, Matusik (MIT, Meta). Code promised on publication.

What it does

A learned simulator of many rigid bodies in contact, from points, no mesh. One token per object, a transformer over objects, a few anchor points per object get an acceleration, Verlet moves them, and a differentiable Kabsch fit turns the anchors into one rigid motion for all the object's points.

Key numbers

- MOVi-B (Kubric, 240 fps) at 100 frames: position RMSE 0.108 m, orientation 12.65 deg; HopNet 0.176 / 17.91, FIGNet 0.516 / 24.96 (Table 1).
- The Kabsch fit inside the network, with gradient through it, lowers 100-step error 0.169 to 0.161 (step 1), 0.146 to 0.136 (step 5) (ablation, Sec. 4).
- One depth camera, each object only its seen side (appendix I, Table "partial"): MOVi-B 100 frames 0.108 full, 0.142 seen side only, 0.129 seen side plus a completion network; spheres 0.078 full, 0.184 seen side, 0.083 completed. Completing the back matters most for round things.
- Input per point: distance to the nearest point of another object or the ground, speed from two frames, offset from the first frame, and mass, friction, restitution of its object (Sec. 3.1).
- History: two frames only, x_{t+1} = f(x_{t-1}, x_t) (Sec. 3); the static scene is only a ground plane, seen through the nearest-point offset.
- Other objects: one token per object, a 4-layer transformer over all object tokens plus 16 registers, gated attention, object position as RoPE (ARoPE) (Sec. 3.1, App. arch).
- Training: multi-step, sequences of T = 8 frames, step size 1, 5 or 10 frames drawn at random; Smooth L1 on anchor position (weight 10) and acceleration (weight 1), before and after the rigid fit; no noise injection, curriculum or scheduled sampling said (App. training). Test: 4 true frames, then rollout to 100 frames.
- Larger step sizes (10) give the lowest 100-frame error: fewer autoregressive calls (Sec. 4, Tab. ablation_steps). MOVi-B at 50 / 100 frames (240 fps): step 10 0.012 m / 0.071 m, step 5 0.020 / 0.090, step 1 0.030 / 0.108. One model for all steps, the step given as FiLM code (s, s^2) in every layer (Sec. 3). No noise, no curriculum, no scheduled sampling (App. training schedule). Coarsest tried: step 10 on 30 Hz humanoid data, 3 Hz effective (App. humanoid). Step 20 at 240 fps (12 fps) is not tested.
- Contact feature exactly: per vertex a 3-vector to the nearest point of any other object or the ground plane, 12 input dims in all; no normals, no relative velocity of the other object, no contact list; objects then meet only through attention between object tokens (Sec. 3.1).
- Without mass, friction, restitution (training means instead): position error 1.19x at 100 frames (App. phys_ablation).
- Cost: 107M parameters at inference, 12 ms per step for 10 objects on an RTX 5080; 300 epochs on A100s (App. F).

Quotes

- "This projection enforces rigidity by construction and improves long-horizon rollout stability." (Sec. 3.2)
- "contact is discontinuous and errors compound over long horizons" (abstract)

For our design

The clearest case of physics inside the model with the engine's tools as layers: gravity-free learned accelerations, Verlet (code), rigid fit (code, with gradient), distance between bodies (code) as input. It shows a learned physics part can take seen-side points and still play contacts, and that the back of a body (shape prior) helps it. It starts from the true state of the first frames, not from video, and is scored on object centres, not on points.

How much was read

TeX: abstract, method, experiments (Tables 1, 2, ablations, partial clouds), appendix I, training schedule and loss, runtime (13 Dec 2026).
