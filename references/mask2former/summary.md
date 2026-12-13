# Mask2Former

arXiv 2112.01527, facebookresearch/Mask2Former. The standard query-based mask head: each query's mask is its embedding dotted with a per-pixel embedding at stride 4 over the whole image.

Read (13 Dec 2026): only the COCO panoptic configs, Base-COCO-PanopticSegmentation.yaml and maskformer2_R50_bs16_50ep.yaml. Paper and code not opened; masked attention, the query MLP and inference merging are from memory, not checked.

- Loss weights (MASK_FORMER in the config): class 2.0, mask (sigmoid BCE) 5.0, dice 5.0, no-object class weight 0.1, deep supervision on every decoder layer (DEC_LAYERS 10, 9 plus the learnable query).
- Mask loss on 12544 sampled points per mask (TRAIN_NUM_POINTS), oversample 3.0, importance ratio 0.75 (PointRend-style uncertain points), not at the full mask.
- Solver: AdamW, lr 1e-4, weight decay 0.05, backbone lr x0.1, full-model grad clip 0.01, step decay, 16 images a batch, AMP.
- Each mask is its own sigmoid in training; one owner per pixel only at panoptic inference (OVERLAP_THRESHOLD 0.8, OBJECT_MASK_THRESHOLD 0.8).

For us: the reference for the tracker's per-object mask head and its loss (per-mask BCE plus dice on dense or sampled pixels of each object's true mask).
