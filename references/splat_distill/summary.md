# Splat and Distill (SnD)

Source: arXiv 2602.06032 (ICLR 2026), TeX source read. https://arxiv.org/abs/2602.06032

3D-aware fine-tuning of DINOv2 ViT-B through feed-forward Gaussians.

- Out-of-domain table (tables/results_ood_datasets.tex), ADE20K aAcc, mIoU, mAcc, VOC aAcc, mIoU, mAcc, KITTI Rel, RMSE:
  - "DINOv2 & 77.39 & 40.78 & 53.31 & 96.20 & 83.00 & 89.36 & 0.0686 & 2.3558"
  - "Fit3D & 82.21 & 48.29 & 60.03 & 96.77 & 85.08 & 90.72 & 0.0679 & 2.2485"
  - "MEF & 80.16 & 45.14 & 56.15 & 95.73 & 80.82 & 87.67 & 0.0772 & 2.4160"
  - "Ours & 83.24 & 50.01 & 61.61 & 96.96 & 85.75 & 91.63 & 0.0631 & 2.1741"
- MEF (multi-view correspondence fine-tuning, 2411.19458) loses 2.2 VOC mIoU; FiT3D and SnD gain.
