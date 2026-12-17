# ShapeR (Meta, CVPR 2026)

Source: arXiv 2601.11514, https://arxiv.org/abs/2601.11514. Weights out, training code not out, CC BY-NC; GitHub facebookresearch/ShapeR, HF facebook/ShapeR.

What it does

Per object from a casual video: posed frames (DINOv2 tokens with rays), SLAM points and masks condition a rectified-flow DiT that denoises a Dora VecSet latent, decoded to a whole shape (SDF). All chosen views are attended at once; there is no recurrent state.

Verbatim

- Sec 3: "We adopt the Dora~\cite{chen2025dora} variant of VecSets~\cite{zhang20233dshape2vecset} as our latent autoencoder."
- Sec 3: "ShapeR formulates object-centric shape generation as a rectified flow process that denoises latent representations learned by a 3D VAE."
- Sec 3 (curriculum): "In the first stage, we train on a large-scale object-centric dataset containing over 600K meshes of diverse semantic categories created by 3D artists."
- Sec 3 (implementation): "During training, conditioning is performed using two randomly sampled views per object, while inference uses up to sixteen selected views at a resolution of $280\times280$ pixels from Aria Mono scene SLAM cameras."

Table (tables/reconstruction_comparison.tex), CD x10^2 / NC / F1:

| Method | CD | NC | F1 |
|---|---|---|---|
| EFM3D | 13.82 | 0.614 | 0.276 |
| FStereo | 6.483 | 0.677 | 0.435 |
| LIRM | 8.047 | 0.683 | 0.384 |
| DP-Recon | 8.364 | 0.661 | 0.436 |
| ShapeR | 2.375 | 0.810 | 0.722 |

For our design

Its inputs match ours (posed frames, points, masks). Trained on true meshes.

How much was read

TeX: Sec 3, comparison table (17 Dec 2026).
