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
(c) Outputs: one target time per query: 3D point in the t_cam frame, surface normal, visibility, point motion, confidence. No 2D output is listed in the method text.
(d) Cost: tab:fps, single A100, max full-video tracks at a target FPS: 550 at 60 FPS, 1,570 at 24, 3,890 at 10, 40,180 at 1 (DELTA 0, 5, 408, 5,770). Head cost per query not given separately.
(e) Ablation, tab:abla_source_patch, ViT-L on Sintel: without patch AbsRel 0.366 (S), ATE 0.173; with patch 0.302, 0.091. Patch size 9x9 best (supplement, fig ablation_patch_size). Backbone size table: ViT-B to ViT-g, AbsRel (S) 0.319 to 0.191. A decoder layer-count ablation was not found in the files read.

Not checked: tab ablation_loss and ablation_resolution, the supplement's decoder width, code (none released).
