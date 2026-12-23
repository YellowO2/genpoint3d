# How the leaders teach stuff beside things, and balance small against big (24 Dec 2026)

MaX-DeepLab arXiv 2012.00759, kMaX-DeepLab (code: bytedance/kmax-deeplab, kmax_deeplab/criterion.py and config.py; google-research/deeplab2, model/loss/max_deeplab_loss.py), and beside them Panoptic-DeepLab, Contrastive Lift 2306.04633, Lovasz panoptic 2106.04555, PanSt3R 2506.21348, Pano3D 2606.14307. Read from TeX and code; nothing run.

- One query per segment (Mask2Former, EoMT, VidEoMT, PanSt3R, Pano3D): a stuff class is one segment, same mask loss as a thing. Cross-entropy is averaged within a mask, then over masks; dice per mask. So a small car weighs as much as the sky.
- kMaX, pixel tags (pixelwise_insdis_loss): 4,096 pixels drawn without repeats, with chance proportional to (picture area / area of the pixel's own mask) to the power 1.5; softmax over the drawn pixels at temperature 0.3; things and stuff alike, unlabelled pixels left out. Weight 1. Its per-pixel kind loss is drawn the same way with power 2.0, weight 1.
- kMaX also keeps a plain cross-entropy averaged over all pixels (softmax_ce_loss, weight 0.3) beside dice (weight 3, summed over matched masks, times 0.75, over the number of queries).
- MaX-DeepLab, tab:losses (COCO; PQ all / things / stuff). Main loss alone 39.5 / 41.8 / 36.1; with the tag loss 42.6 / 48.1 / 34.1; with the per-pixel mask loss 43.3 / 46.4 / 38.6; both 45.1 / 50.1 / 37.6; both and a per-pixel kind 45.7 / 49.8 / 39.4. The tag loss helps things and hurts stuff; the kind loss helps stuff only. The plain per-pixel loss is there to "focus on large masks when the Dice term is overwhelmed by small objects".
- Panoptic-DeepLab (Cityscapes config): grouping loss on things only (IGNORE_STUFF_IN_OFFSET True); every pixel has a kind; in the kind loss, things under 4,096 px weigh 3, and only the hardest 20% of pixels count.
- Contrastive Lift (08.appendix, l.162): tag loss only on pixels whose kind is a thing, stuff masked out. Lovasz panoptic (body, l.255-264): stuff is told by its class, seeds for grouping are trained to zero on it.
- IGGT4D: tag loss on labels over 0, averaged per object; no word on stuff.
- Pano3D (04_experiments, l.55): queries beat UNITE's tags with clustering by 16.6 mIoU on ScanNet.

Not found: the area sampling tested on and off; stuff in against out of a tag loss in a 2025 or 2026 video paper.
