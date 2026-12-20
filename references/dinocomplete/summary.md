# DinoComplete (TUM, 2026)

Source: arXiv 2605.26949 (NeurIPS 2026 style). TeX read in full (main text and efficiency table). Code, weights and licence not found in the paper.

What it does

Deterministic completion of one object: a partial TSDF in a 32^3 dense grid goes to the complete TSDF. A student net predicts voxel-aligned DINO features (distilled from multi-view DINOv3 fused into voxels) from the partial TSDF; geometry and distilled features are fused by voxel Mamba (Hilbert-ordered state-space, plus multi-scale chunk branches) and a 3D CNN decoder. Not generative, one forward pass, no noise, no sampling steps.

Facts for the question

- Representation: dense 32^3 TSDF grid, no learned latent.
- Network: 3D CNN plus Voxel Mamba, 25.97M parameters (Table efficiency).
- Conditioning: the partial TSDF is the input; the seen part is not forced exact, the net predicts the whole TSDF (residual from the TSDF branch).
- Time: 28.68 ms per sample, 0.292 GB (Table efficiency). PatchComplete 182.85M, 65.56 ms; DiffComplete 43.09M, 3115.85 ms.
- Training data: ShapeNet (PatchComplete virtual scans), fine-tune on ScanNet with Scan2CAD targets. Not Objaverse, no rendered depth pipeline.
- Cost: student 30 epochs about 2 h, completion net 80 epochs about 2 h, on 5 A40; ScanNet fine-tune 3 min.

Key numbers (CD x1e-3-style / IoU, unseen categories)

| Table | Method | Avg CD / IoU |
|---|---|---|
| synthetic_unseen | DiffComplete | 4.10 / 67.5 |
| synthetic_unseen | SC-Diff | 4.08 / 68.2 |
| synthetic_unseen | BridgeShape | 4.06 / 70.1 |
| synthetic_unseen | DinoComplete | 3.64 / 71.1 |
| real_unseen (ScanNet) | BridgeShape | 6.99 / 53.5 |
| real_unseen (ScanNet) | DinoComplete | 7.09 / 53.0 |
| module_ablation | TSDF only | 4.29 / 66.1 |
| module_ablation | DINO only | 3.79 / 70.1 |

Quote: "deterministic and efficient shape completion framework" (abstract).

For our design

A cost data point: a 26M, 29 ms deterministic net reaches diffusion-level quality at 32^3 with 4 h of training. Caveats: 32^3 is coarse, ShapeNet only, deterministic (the mean of the possible shapes, blurry for ambiguous hidden sides), no Objaverse. The distilled-DINO-feature idea is separate and cheap.

How much was read

Whole main text, tables, efficiency table. Appendix and bib not read.
