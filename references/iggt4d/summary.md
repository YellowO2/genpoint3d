# IGGT4D

Source: arXiv 2607.19228.

What it does

DA3-Giant tuned to run causally, with an 8-D instance embedding per pixel, clustered into instances through the video.

Key numbers

- Ablation, mIoU: full 0.3098, without geometry-aware attention 0.2970, without two-stage training 0.2937.
- Training: InsScene4D-147K, 16 H20, 6 epochs geometry then 9 joint; 24 frames per batch in clips of random length 1 to 24; instance parts lr 2e-4.
- Code, training/datasets/common/augmentation.py: colour jitter 0.5/0.5/0.5/0.1 at p 0.9, grayscale 0.05, blur 0.07.

For our design

Clustering, not queries; useful for its augmentation and its random clip length.

How much was read: TeX method, experiments; the augmentation file (22 Dec 2026).
