# MGPC (CAS Institute of Automation, 2026)

Source: arXiv 2601.03660. Code GitHub L-J-Yuan/MGPC (MIT); weights on Google Drive; training code promised after acceptance (per our README row). TeX read in full.

What it does

Deterministic point cloud completion, one forward pass: 2048 partial points (back-projected from rendered depth, with noise) go to 8192 (or 2048) completed points. Not generative, no latent, no diffusion. Point tokens from a KNN plus self-attention encoder, optional DINOv2 image tokens and CLIP text token (frozen), fused by 8 Transformer blocks with modality dropout (condition tokens replaced by learned placeholders with probability p, best near 0.5), then a progressive decoder: MLP coarse points, then 2 upsampling units, each doubling the points, with multi-scale HyperCD loss.

Facts for the question

- Representation: point cloud out; no occupancy or SDF, no mesh.
- Parameters and inference time: not reported in the TeX (searched "param", "FLOPs", "ms").
- Conditioning: partial points as tokens, image and text tokens concatenated; seen part not kept exact (net regenerates all points; input-centric normalisation, not ground-truth-centric).
- Training data: MGPC-1M, built from Objaverse plus GSO plus ShapeNet; Blender path-traced RGB-D at 20 Fibonacci-grid views, depth back-projected with sensor noise, GPT-4V filter of bad Objaverse models. 53k training models, over 1M pairs, over 1000 categories; test 1k models, 20k pairs. Trained 100 epochs on 4 RTX 4090, batch 128.

Key numbers (Table single-modal comparison, MGPC-1M test, CD x1000 / F1)

| Method | Avg CD-l2 | CD-l1 | F1 |
|---|---|---|---|
| PCN | 0.766 | 12.38 | 0.567 |
| PoinTr | 0.485 | 10.11 | 0.681 |
| SeedFormer | 0.463 | 9.85 | 0.678 |
| AdaPoinTr | 0.408 | 9.03 | 0.751 |
| MGPC | 0.378 | 8.57 | 0.772 |

Scaling figure: going from 250k to 500k to 1M pairs lowers CD steadily (about 30 percent over the range, both MGPC and AdaPoinTr). Compared with cross-modal XMFNet, about 32 percent relative gain (2048 points).

For our design

The most useful part is the data recipe: Objaverse rendered depth back-projected with noise, input-centric normalisation (no ground-truth centre at test), and VLM filtering of bad meshes. As a model it is a point-set regressor, so no surface, and deterministic. Gains are small against AdaPoinTr (CD 0.408 to 0.378).

How much was read

Whole TeX (method, data, experiments, ablations). Code not opened.
