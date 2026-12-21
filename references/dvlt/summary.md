# DVLT (Deja View)

Source: arXiv 2605.30215 (NeurIPS 2026). Read from the TeX (references/dvlt/source).

What it does

A VGGT-style reconstruction model whose decoder is one frame plus global block looped K times with continuous step gates, so one checkpoint runs any K in its training range. Pi4 copies this loop.

Key numbers

- Shared against distinct layers (Table ablation_block, ViT-B, 100K iterations, mean of 5 benchmarks), Rel.L2 / IR / AUC@3 / AUC@30: 16 distinct blocks 0.056 / 61.1 / 23.0 / 82.0; one shared block 0.045 / 66.4 / 30.2 / 84.8; plus residual gates 0.042 / 67.0 / 31.5 / 85.9; plus state gate 0.040 / 69.2 / 33.3 / 86.9.
- Pass count (Table ablation_iterative, AUC@3): trained at 12, run at 12: 30.4; trained at 16, run at 12: 24.5; trained K in 8 to 16, run at 12: 29.6. Run at 16: 27.3 / 33.8 / 33.3.
- Fixed-K models K = 8 / 12 / 16 / 24 (supplement): AUC@3 24.3 / 30.4 / 33.8 / 35.3, Rel.L2 0.052 / 0.044 / 0.041 / 0.042; little gain past 16.
- K sampled Beta(2,1) on [8,16], run at 2 / 4 / 8 / 12 / 16: AUC@3 0.2 / 3.5 / 21.2 / 29.6 / 33.3; on [2,16]: 1.1 / 9.4 / 26.3 / 32.2 / 34.6.
- Fewer passes: rebuilding the step grid for the new K beats stopping a 16-step run early (K = 8, AUC@3 0.31 against 0.44 rebuilt).
- Past the trained K: best near the trained count, collapses about 30 (channels grow without bound); feeding the input again did not help.
- Why it works (their reading): the loop refines in one direction and does an iterative correspondence search; match hit rate rises over the 16 passes to 79.8% on MegaDepth (DINOv2 49.3%).

Recipe

- Stage 1: AdamW lr 3e-4, weight decay 0.05, cosine, no warmup, 200K iterations, backbone at 0.1x; 2 to 18 views at 504 px; losses equal weight, camera translation, rotation, fov weights 1, 1, 0.5.
- Stage 2: a new conv depth head, everything else frozen, 40K iterations at 1e-4 with a 500-step linear warmup.
- Swapping in the new head end to end was worse than the two stages: AUC@3 23.0 against 31.0, AbsRel 0.152 against 0.125.
- Frozen backbone worse than 0.1x lr.

For our design

The evidence for one shared block over 16 distinct ones, and for sampling the pass count to run fewer passes.

How much was read

TeX: method, ablations (ablation_block, ablation_iterative), supplement (fixed specialists, sampler, beyond K_max, training details), 22 Dec 2026.
