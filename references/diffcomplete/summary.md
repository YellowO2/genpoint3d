# DiffComplete

Source: arXiv 2306.16329, NeurIPS 2023. Code listed as "will make available"; GitHub Ruihang-Chu/DiffComplete exists but SC-Diff says its weights are not open (Fig. results_3dpn caption). Not checked by running.

What it does

Completes a partial scan to a full shape directly on a dense 32^3 grid, no latent. Input is a TSDF scan, output a TUDF (unsigned, so open meshes work). A 3D U-Net (improved-DDPM style, middle block with self-attention) denoises x_t, and a ControlNet-like branch (own weights, encoder and middle only) reads the scan. Control features go through 1x1 convs and are added to the encoder skip features at every decoder level. Single stage, no refinement above 32^3. Parameter count not stated.

Key numbers

- Condition fusion (tab:fusion_opr, 3D-EPN chair): cross-attention l1 0.12; concat l1 0.07; addition l1 0.07, MMD 0.002, TMD 0.025. Addition is cheapest.
- Fusion levels (tab:fusion_level): control features at all decoder levels beat 1/8 only (CD 4.1 vs 4.8) but lower diversity (TMD 0.025 vs 0.031).
- 3D-EPN, l1 on TUDF, average (tab:epn_bench): 3D-EPN 0.374, AutoSDF 0.217, RePaint-3D 0.266, PatchComplete 0.088, DiffComplete 0.053.
- Unseen classes, ScanNet (tab:patch_realworld): CD/IoU 7.18/51.3 vs PatchComplete 7.52/49.5.
- Several scans (tab:multi_condition): 1, 2, 3 scans give l1 0.07, 0.05, 0.04; occupancy-aware fusion 0.05 vs plain average 0.13 (tab:occ_aware).
- Sampling: T=1000, DDIM at T/10 = 100 steps, about 3 to 4 s per shape on an RTX 3090 (Limitations).
- Training: 200k iterations, 4 RTX 3090, about 2 days, batch 32, lr 1e-4, from scratch (starting from pretrained was worse, tab:supp_training). 3D-EPN: 25,590 shapes, 8 classes, one model per class.

Observed part kept exact: no. The scan is only a feature condition, the output is free to differ. RePaint-style replacement scored much worse (0.266 vs 0.053).

For our design

The closest fit to a small explicit-grid completer: addition-fused control branch, 100 steps, seconds. Limits: 32^3 only (authors suggest sparse conv or octree), one object, a clean scan, no hidden-part flag beyond TSDF sign.

How much was read

Full TeX: method, main tables, ablations, supplement tables.
