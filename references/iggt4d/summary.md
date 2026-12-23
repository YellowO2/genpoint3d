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

Loss and grouping, from code (24 Dec 2026)

- training/train_utils/losses.py, instance_loss: distance of each pixel to its object's mean tag in that frame, beyond 0.15, averaged per object and then over objects; mean tags in a frame pushed 1.10 apart, only the nearest min(5, K // 2); across frames mean tags pulled within 0.30 (weight 2) and pushed 1.00 apart. Objects under 50 px in a frame are skipped. Labels are brought to the tag map's size by nearest pixel.
- iggt4d/streaming_cluster.py: a seed takes pixels above cosine 0.9, grows to touching ones above 0.85, keeps groups of 200 px or more. The paper says 0.95 and 0.90.
- tab:clustering_sensitivity, T-mIoU: 0.95/0.90 59.25, 0.90/0.85 54.22, 0.85/0.80 48.86. tab:clustering_quality: its streaming grouping 59.25, HDBSCAN on the same tags 60.02, IGGT 51.68.
- No comparison with queries in the paper. Entity3R has one (entity3r/summary.md).
