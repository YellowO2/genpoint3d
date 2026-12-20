# RiCo

Source: arXiv 2610.12333, ICLR 2027 submission. No code link.

What it does

A learned simulator of rigid bodies in contact on point clouds (1024 points per object, up to 10 objects). Each point gets its own state plus 4 nearest contact candidates on other objects (with a signed distance to the other surface), a per-object point transformer mixes them, 8 fixed anchors per object predict a second-order correction to constant displacement (Verlet), and Kabsch turns the anchors into one rigid move.

Key numbers

- Table main-exp, position m / orientation deg at 100 frames: MOVi-A RiCo 0.115 / 11.40, RigidFormer 0.177 / 18.32, HopNet 0.196 / 18.83; MOVi-B RiCo 0.111 / 9.54, RigidFormer 0.161 / 15.33, HopNet 0.176 / 17.91; at 50 frames MOVi-B 0.032 / 2.59 vs RigidFormer 0.050 / 3.97.
- RigidFormer here is RiCo's own reimplementation (official code not published); RigidFormer's newer arXiv version reports MOVi-B 0.108 m at 100 frames, so the position gap may be small; orientation still favours RiCo (9.54 vs 12.65).
- Input: 2 past states (context 2, target 1); per point position, displacement, offset from start, object mass, friction, restitution, static flag (App.).
- Size: token 384, 6 point-transformer blocks plus 6 anchor-decoder blocks, 12 heads, FFN 1536 (App. table); parameters not stated (roughly 20 to 30M by this width and depth, my estimate).
- Training: teacher forcing only, AdamW, batch 128, bf16, 60 epochs, cosine 1e-4 to 1e-5, no autoregressive fine-tuning, no input noise (App. training table). Smooth L1 on anchor second differences before and after the rigid fit.
- Zero-shot to 270 objects; real billiards: 272 mm at 100 frames against a physics engine's 183 mm, blamed on camera-estimated positions (Sec. sim-to-real).

Quotes

- "learned corrections to a constant-displacement extrapolation" (Sec. anchor update)

For our design

The newest MOVi leader, and its output is exactly ours: one rigid move per object per frame, as a learned correction to constant speed. Input is clean true states with complete point clouds; noisy, estimated or seen-side-only input is not tested, and its sim-to-real test shows camera errors hurting it more than an engine.

How much was read

TeX: method, Table main-exp, generalization, scalability, sim-to-real, appendix architecture and training tables (20 Dec 2026).

## Contact, exactly (Sec. 3.2, App. state and contacts)

- Point state, 15 dims: x - c (centre of mass), dx (frame difference, not divided by dt), normal, [1/m, mu, e], x - x0.
- Contact candidates: AABB broad phase within rho = 0.1 m, then pairwise surface-point distances, top-K per point, K = 4 (K = 1, 4, 8 about equal). Beyond rho the slot is masked.
- Floor: the point's projection onto the plane, normal (0,0,1), zero displacement and zero inverse mass, the plane's friction and restitution; it competes in the same top-K.
- Contact descriptor per candidate, 14 dims: unit direction to it, signed offset (x - y) . n_ext, n_ext, dy - dx, its [1/m, mu, e], static flag.
- Fusion per point: RMSNorm(phi_s(s) + sum softmax(-d / tau) phi_c(eta)), tau learnable (0.005 start, 1e-4 floor).
- No attention between objects: a point transformer per object (6 blocks, 384 wide); objects meet only through the descriptors. 8 FPS anchors, cross-attention decoder, Verlet, Kabsch.
- Training: teacher forcing, 2 context frames, no noise, no rollout fine-tune, 60 epochs; contacts cached for training and recomputed on predicted geometry at rollout. Step 1 at 240 fps only.
