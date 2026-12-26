# D4RT

Source: arXiv 2512.08924 (D4RT, query-based 4D reconstruction and tracking, Google DeepMind). TeX in d4rt/source.

What it does

A ViT encoder with frame-wise and global attention turns the video into a global scene representation. A small cross-attention decoder answers any query (u, v, t_src, t_tgt, t_cam) independently, so depth, tracks, point clouds and poses are all the same query.

Query head (18 Dec 2026)

(a) Query: Fourier(u,v) plus learned discrete embeddings of t_src, t_tgt, t_cam, plus an embedding of the 9x9 RGB patch around (u,v) in the source frame.
- "adding the Fourier feature embedding of the 2D coordinates (u, v) to the learned discrete timestep embeddings" (method)
- "augmenting the query with an embedding of the local 9x9 pixel RGB patch ... dramatically improves performance" (method)
(b) Head: 8-layer cross-attention decoder, 144M parameters (ViT-g encoder 1B); ablations use ViT-L with 6 decoder layers. One pass, no self-attention between queries.
- "we have empirically observed major performance drops when enabling self-attention between queries" (method)
(c) Outputs: one target time per query: 3D point in the t_cam frame, surface normal, visibility, point motion, confidence. The 2D position is an extra output for training.
(d) Cost: tab:fps, single A100, max full-video tracks at a target FPS: 550 at 60 FPS, 1,570 at 24, 3,890 at 10, 40,180 at 1 (DELTA 0, 5, 408, 5,770). Head cost per query not given separately.
(e) Ablation, tab:abla_source_patch, ViT-L on Sintel: without patch AbsRel 0.366 (S), ATE 0.173; with patch 0.302, 0.091. Patch size 9x9 best (supplement, fig ablation_patch_size). Backbone size table: ViT-B to ViT-g, AbsRel (S) 0.319 to 0.191. A decoder layer-count ablation was not found in the files read.

Training and what mattered (27 Dec 2026)

- Trained end to end, encoder included (method, supplement). Nothing in the paper compares a frozen encoder with a trained one.
- Losses (supplement): L1 on the 3D point after dividing by mean depth and sign(x) log(1+|x|), weight 1, weighted by a predicted confidence (0.2); 2D position 0.1, visibility 0.1, point motion 0.1, normal 0.5. AdamW, peak rate 1e-4, weight decay 0.03; ablations 300k steps, batch 16.
- Queries: t_src, t_tgt, t_cam uniform at random, t_tgt = t_cam 40% of the time, 30% of points near depth or motion edges.
- Camera turn is never an output: a grid of points is asked for in two camera frames and Umeyama gives the rigid move (method). It is done after the network, not trained through.
- Every ablation is on Sintel depth and camera pose; none measures tracking or moving things. RPE-R (camera turn, deg): full 0.245; no patch 0.262; no confidence +0.115; no visibility +0.022; no point motion +0.007; no 2D position -0.028; no normal -0.022; encoder from random weights 1.126; ViT-B 0.266 to ViT-g 0.160 (tab:abla_model_size, whose ViT-L 0.191 does not match the 0.245 of the other tables).

Code

DeepMind's is not out. OpenD4RT (github Lijiaxin0111/Open-d4rt, d4rt/repo) is another group's version with weights and training code: cross-attention only over all the video's tokens, ViT-g from VideoMAE2, nine public datasets, 4,096 queries a clip.

For our design

- Copy: a query starts from what it saw (place, source frame, image patch), not from a learned number, and reads every frame at patch level.
- The paper does not show that this carries over with a frozen encoder.
- Pi4's own track head (CoWTracker's) samples the target frame where its current match lands and corrects, step after step. For a shape: sample at its own surface points under its current move, and correct the one move.

How much was read: method, supplement, ablations, their tables; OpenD4RT's decoder, query embedding, sampler, loss and one config. Not read: the paper's related work, ablation_resolution's numbers, OpenD4RT's encoder and trainer.
