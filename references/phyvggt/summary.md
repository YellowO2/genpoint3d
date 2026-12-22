# PhyVGGT

Source: arXiv 2611.22244. No code seen.

What it does

Part queries (256-D, 3 decoder blocks) on frozen VGGT give part masks through a video of one articulated object, then each part's joint. The queries read frame and global tokens of 4 layers (4, 11, 17, 23) with DINOv2 patch tokens and VGGT tracking features, because deep global tokens blur moving edges. Motion is a reweighted Procrustes fit on matched points of each part.

Key numbers (accuracy within 10 degrees; tab:real, tab:syn)

- Fit against a direct regression head trained on the same features, masks and clips: Arti4D 60.4% and 2.0%, D3D-HOI 72.4% and 6.3%, own synthetic Syn-10 77.8% and 19.8%.
- The winner also uses a Manhattan-frame prior; the fit alone is 54.3% on Syn-10.
- Trained on 6,264 synthetic clips.

For our design

A frozen backbone works for query masks when several layers and image features are read. Its regression control fails to carry over, but the task is a joint axis, not a free 6-DoF move.

How much was read: TeX method, experiments (22 Dec 2026).
