# LaS-Comp (2602.18735)

Training-free shape completion with a 3D foundation model (TRELLIS, Direct3D-S2). Stage 1 explicit replacement (ERS): in latent space, decode, replace observed voxels with the partial, re-encode. Stage 2 implicit refinement (IAS): one-step gradient alignment. Plus a partial-aware noise schedule (PNS). 20 s per shape (TRELLIS), 15 s (Direct3D-S2) on an H200.

Table ablation (CD / EMD, Redwood then Synthetic): (a) latent replacement only 2.15/2.93, 2.33/2.78; (b) without ERS 3.42/4.94, 3.53/4.85; (c) without PNS 1.94/2.56, 2.27/2.67; (d) without IAS 1.88/2.14, 1.17/1.56; (f) full 1.42/1.84, 1.11/1.41. IAS optimisation with 10 steps per timestep gives no gain over (f).
No comparison against conditioning-only.

For us: hard replacement in latent space leaves seams; a refinement pass fixes them.
Read: method and ablation table; experiments section only grepped.
