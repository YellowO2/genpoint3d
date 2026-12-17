# Multi-View Foundation Models

Source: arXiv 2512.15708 (Dec 2025), TeX source read. https://arxiv.org/abs/2512.15708

Adapts DINOv2, DINOv3, CLIP and SAM to be consistent across views while keeping their semantics.

- Table "Reconstruction vs. Lifting" (tables/recon_vs_lift.tex). Caption: "While reconstruction models prioritize geometry, they effectively destroy the foundation model itself, evidenced by the catastrophic failure on ImageNet KNN classification". "VGGT - encoder" is "DINOv2 backbone + Alternating-Attention encoder".
  - "Base DINOv2 & 22M & 62.50% & 84.37% & 0.1029 & -"
  - "VGGT - encoder & 909M & 8.39% & 18.08% & 0.1140 & 0.1636"
  - Columns: KNN zero-shot ImageNet top-1, top-5, ScanNet++ localisation error, similarity to the base features.
- Their own lifting keeps 58.02% top-1.
- This is class semantics (ImageNet KNN), not objects or masks.
