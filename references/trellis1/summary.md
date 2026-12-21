# TRELLIS (Microsoft, arXiv 2412.01506), read for its model-size ablation only

Structured latent (SLat) on a sparse 64^3 grid, two rectified-flow transformers, up to 2B parameters, about 500K assets from Objaverse(XL), ABO, 3D-FUTURE, HSSD (Experiments, training).

Key numbers (Table ablation_scale, text-to-3D, three sizes B, L, XL; the parameter counts were not found in the TeX files grepped)
- Training set FD_dinov2: B 121.45, L 99.92, XL 93.96.
- Toys4k FD_dinov2: B 265.26, L 238.60, XL 237.48. CLIP score moves 26.47, 26.60, 26.70.
- Quote (Ablation, model size): "increasing the model size consistently improves" generation. Gain from L to XL on unseen Toys4k is small.

For us: a size ablation exists only for generation quality at 500K objects; no data-size ablation. Not evidence for a 6.5M net on 7,000 objects.

Read: experiments section, ablation tables. Not read: method, appendix.
