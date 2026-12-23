# Mask2Former

arXiv 2112.01527, facebookresearch/Mask2Former. The standard query-based mask head: each query's mask is its embedding dotted with a per-pixel embedding at stride 4 over the whole image.

Read (13 Dec 2026): only the COCO panoptic configs, Base-COCO-PanopticSegmentation.yaml and maskformer2_R50_bs16_50ep.yaml. Paper and code not opened; masked attention, the query MLP and inference merging are from memory, not checked.

- Loss weights (MASK_FORMER in the config): class 2.0, mask (sigmoid BCE) 5.0, dice 5.0, no-object class weight 0.1, deep supervision on every decoder layer (DEC_LAYERS 10, 9 plus the learnable query).
- Mask loss on 12544 sampled points per mask (TRAIN_NUM_POINTS), oversample 3.0, importance ratio 0.75 (PointRend-style uncertain points), not at the full mask.
- Solver: AdamW, lr 1e-4, weight decay 0.05, backbone lr x0.1, full-model grad clip 0.01, step decay, 16 images a batch, AMP.
- Each mask is its own sigmoid in training; one owner per pixel only at panoptic inference (OVERLAP_THRESHOLD 0.8, OBJECT_MASK_THRESHOLD 0.8).

For us: the reference for the tracker's per-object mask head and its loss (per-mask BCE plus dice on dense or sampled pixels of each object's true mask).

Read for the question: does a query read the whole image or a local region (arXiv 2112.01527, Meta/UIUC, CVPR 2022, code out: facebookresearch/Mask2Former, cloned at repo/).

Read type: masked attention. Cross-attention is limited to the foreground of the query's previous-layer mask ("extracts localized features by constraining cross-attention within predicted mask regions"). In code (modeling/transformer_decoder/mask2former_transformer_decoder.py) the mask is einsum(mask_embed, mask_features) at stride 4, bilinearly resized to the level's size, sigmoid below 0.5 is masked, detached, and passed as memory_mask to nn.MultiheadAttention. So it is an additive mask on dense attention: compute stays dense (no crop, no saving). A query with an empty mask attends everywhere (line 398).

Resolution: pixel decoder (6 MSDeformAttn layers) gives strides 1/8, 1/16, 1/32 fed round-robin to the decoder layers (3 layers per round, 9 layers); per-pixel embedding at 1/4 for mask logits. Point loss: 12544 sampled points per mask, 3x less training memory.

Ablations, R50 COCO (AP / PQ / mIoU / FLOPs):
- full 43.7 / 51.9 / 47.2 / 226G
- no masked attention 37.8 / 47.1 / 45.5 / 213G
- no high-res (single 1/32) 41.5 / 50.2 / 46.1 / 218G
- single 1/16 43.0 / 51.5 / 46.5 / 222G; single 1/8 44.0 / 51.8 / 47.4 / 239G; naive multi-scale 44.0 / 51.9 / 46.3 / 247G; round-robin 43.7 / 51.9 / 47.2 / 226G
- attention variants: cross-attn 37.8, SMCA 37.9, mask pooling (K-Net) 43.1, masked attention 43.7 AP
- appendix: foreground share of attention about 20% for cross-attention, almost 60% for masked; one masked layer beats 9 cross-attention layers.

Small objects (COCO val, AP / AP_S / AP_M / AP_L): R50 100 queries 43.7 / 23.4 / 47.2 / 64.8 (226G, 9.7 fps); Mask R-CNN R50 400ep 42.5 / 23.8 / 45.0 / 60.0 (358G); MaskFormer R50 34.0 / 16.4; Swin-L 200 queries 50.1 / 29.9 / 53.9 / 72.1 (868G, 4.0 fps); QueryInst 300 queries 48.9 / 30.8; Swin-HTC++ 49.5 / 31.0. The text says +7.0 AP_S over MaskFormer but "APS still lags"; limitations say it struggles with small objects. So the RoI methods keep a small edge on AP_S at equal AP; this is the only RoI-vs-query numbers found (no dedicated paper found).

How much was read: sections approach, expts, appendix TeX; the decoder file. Not read: video version (Mask2Former-VIS).

Video version, config code only (22 Dec 2026): Mask2Former-VIS starts from the COCO instance model, samples 2 frames within 20, flips, sizes 360 and 480, 100 queries, 10 supervised layers, weights class 2, mask 5, dice 5, no object 0.1, lr 1e-4 (backbone x0.1), gradient clip 0.01, batch 16, 6,000 iterations.

Point sampling in the mask loss, from code (24 Dec 2026): mask2former/modeling/criterion.py and config.py; detectron2 projects/PointRend/point_rend/point_features.py, get_uncertain_point_coords_with_randomness.

- For each matched mask on its own: 3 x 12,544 = 37,632 places drawn evenly at random (continuous coordinates), the predicted mask read there bilinearly. The 75% kept as least sure (9,408) are those with the smallest absolute logit, so nearest to 50%. The other 25% (3,136) are fresh random places. No gradient through the choosing. The truth is read at the same places.
- Cross-entropy is averaged over a mask's own points, then over masks, so every object weighs the same; dice on the same points.
- It saves memory, it does not add accuracy (tab:ablation:matching, matching loss / training loss, COCO AP, memory): mask / mask 41.0, 18G; mask / point 41.0, 6G; point / mask 43.1, 18G; point / point 43.7, 6G. The gain is from matching with points. Not measured there: outlines, or small objects, with and without.
