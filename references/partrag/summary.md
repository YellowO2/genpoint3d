# PartRAG (arXiv 2602.17033, 2026)

Single image to part-level 3D (PartCrafter backbone, DiT 21 blocks, width 1024) with retrieval from a library of 1,236 part-annotated objects, contrastive 2D-patch to 3D-part alignment.

Key numbers (Objaverse val; Table ablation_components, ablation_retrieval)
- PartCrafter 0.1726 CD / 0.7472 F; plus retrieval (top-3) 0.1598 / 0.779 (CD down 7.4%); full 0.1528 / 0.844.
- Top-k: k=1 0.1567, k=3 0.1528, k=5 0.1541, k=10 0.1556. Encoder: CLIP 0.1582, DINOv2 0.1549, both 0.1528.
- Training time 24 h to 36 h.

For us: a small library (1.2K) gives a modest gain (about 7% CD from retrieval alone) on top of a pretrained generator, not a replacement. Numbers are from a short paper with round-number tables; moderate trust.

Read: abstract, method summary, ablation tables. Not read: editing section.
