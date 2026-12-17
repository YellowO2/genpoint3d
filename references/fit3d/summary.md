# FiT3D

Source: arXiv 2407.20229 (ECCV 2024), TeX source read. https://arxiv.org/abs/2407.20229

Fine-tunes DINOv2 on features lifted to 3D Gaussians across views, then linear probes.

- Sec 3 "Feature assembly": "We concatenate original 2D features with our fine-tuned features. We observe this is key to preserving the generalization ability of the original 2D feature extractor".
- Out-of-domain table (tables/out_of_domain.tex), ViT-S:
  - "DINOv2 & 56.74 & 44.28 & 79.73 & 90.61 & 81.14 & 95.72 & 3.03 & 0.10"
  - "+ Ours & 58.71 & 45.93 & 81.05 & 91.04 & 82.35 & 96.14 & 2.91 & 0.09"
  - ADE20K mIoU 44.28 to 45.93, VOC mIoU 81.14 to 82.35.
