# SDF-Sim (2405.14045)

What it does: FIGNet-style simulator where each object's shape is a learned SDF MLP. Surface nodes of object i query object j's SDF; if distance <= D they link to object j's object node. Edges grow with nodes, not quadratically. Scales to 1.1M nodes, 512 spheres in a bowl.

Read: methods, results, appendix (training and tables).

Static scene: no special treatment found. The floor is not mentioned beyond "objects are thrown on the floor"; it is one more object with its own shape. There is no separate learned field for the floor.

Collision edge features: [closest point on j minus node, closest point minus object-j center, both norms], closest point from SDF value and gradient.

History and training: 3 positions (2 velocities), node features [v, |v|, mass, friction, restitution]. One-step MSE on per-node acceleration, Gaussian input noise N(0, 0.003), 10 message-passing steps, MLPs 2x128 LayerNorm. No multi-step loss. Shape matching at rollout.

Numbers (appendix tables, 50-step, translation m / rotation deg)
- MOVi-B: SDF-Sim 0.16 / 18.0; FIGNet 0.14 / 15.0; FIGNet* 0.13 / 15.9. Graph edges 6196 vs 8613 (FIGNet*), 24570 (FIGNet). Peak memory 38.8 vs 63.8 vs 94.5 MiB.
- MOVi-C: SDF-Sim 0.24 / 23.2; FIGNet* 0.18 / 19.7; others out of memory.
- Text: 28% fewer edges than FIGNet* on B, 33% on C; runtime 36% and 43% lower; memory 39% and 43% lower.
- SDF MLP width 32, 64, 128 (8 layers): simulator accuracy similar, so it tolerates SDF noise.
- Limitation: one SDF must be trained per shape.

For our design: an SDF is a way to give distance-to-surface for any static scene, but the paper has no static-scene ablation. Accuracy is slightly below FIGNet.
