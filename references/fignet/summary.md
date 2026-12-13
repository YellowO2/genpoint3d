# FIGNet: Learning rigid dynamics with face interaction graph networks (2212.03574)

What it does: meshes as graphs. Collision edges join faces (not nodes) of different objects within d_c = 0.1, found with a BVH; each object has an object node linked to all its mesh nodes. Predicts per-node acceleration, shape matching recovers rigid motion at inference.

Read: methods, results, appendix (text and tables). Plot values not read from the PDFs.

Static scene
- The floor is an ordinary mesh of two huge triangles, flagged kinematic (k_i = 1, position set externally, plus a feature of its next-step motion). Floor faces connect to object faces by the same face-face edges.
- Baselines (node-based collisions) need a subdivided floor (triangles at most 1.5, marked +) or an implicit floor (distance to floor clamped at d_c, marked *). The implicit floor assumes a fixed set of big immovable objects and cannot take varying walls.
- Generalizes to inclined, curved, concave surfaces unseen in training; MIT Pushing uses mass 0 for the pusher.

History and features: h = 2 (velocities x_t - x_{t-1}, x_{t-1} - x_{t-2}), static object properties (mass, friction, restitution), kinematic flag. Face-face edge: closest-point displacement, spanning vectors, normals, norms.

Training: per-node MSE on acceleration; random-walk noise as GNS/MGN (exact std not given) plus random rotation about Z; no pushforward. 1M steps, batch 128, 8 TPUs, Adam lr 1e-3 to 1e-4. MLPs 2x128, LayerNorm, 10 unshared message-passing steps.

Numbers (appendix tables, 50-step rollouts, translation m / rotation deg / collision edges)
- MOVi-A: FIGNet 0.115 / 14.4 / 233; MGN-LargeRadius+ 0.119 / 15.1 / 10637; MGN+ 0.705 / 31.2 / 4; DPI-Reimpl* 0.180 / 20.8 / 2515.
- MOVi-B: FIGNet 0.127 / 14.0 / 1386; DPI* 0.368 / 26.9; MGN-LargeRadius* 0.460 / 26.3; MGN* 0.538 / 26.9.
- Collision radius (MOVi-A): 0.05: 0.151 m, 16.8 deg; 0.1: 0.115, 14.4; 0.5: 0.105, 13.4.
- Runtime: MOVi-A 0.094 s (FIGNet) vs 0.258 (MGN-LargeRadius+); MOVi-B 0.342 s vs DPI 0.145, MGN* 0.175.
- Ablations (plots): face-face to node-node collisions hurts most; removing the object node hurts a lot on MOVi-B, little on MOVi-A.
- Trained on MOVi-A, tested on MOVi-B, beats baselines trained on MOVi-B. Real MIT Pushing: beats MuJoCo and PyBullet.

For our design: the floor and obstacles can simply be more objects in the graph, with a kinematic flag; this scales to varying scenes, unlike an implicit floor feature.
