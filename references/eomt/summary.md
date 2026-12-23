EoMT (arXiv 2503.19108, TU/e, CVPR 2025, code out: tue-mps/eomt, cloned at repo/).

Read type: whole image, joint attention. Learnable queries are concatenated with ViT patch tokens after the first L1 blocks; in the last L2 blocks (L2=4 for ViT-L) they self-attend jointly with all patches. No pixel decoder, no multi-scale, no adapter.

Resolution: single scale, stride 16 (patch 16), input 640x640; logits from queries dot a mask MLP on features upscaled to stride 4.

Masked attention is used only in training, and annealed out (P_mask 1.0 to 0.0) so inference has none. COCO panoptic ViT-L (GFLOPs / FPS / PQ): mask in train and inference 828 / 61 / 56.2; mask in training only 669 / 128 / 27.4; never masked 669 / 128 / 53.2; annealed 669 / 128 / 56.0. So masked attention is worth about 3 PQ in training, and costs 20% more compute and half the speed if kept at inference.
Steps: ViT-Adapter + M2F 57.1 PQ; EoMT 56.0 PQ, 4.4x faster; dropping adapter, pixel decoder and multi-scale costs only 0.4 PQ. Gap to M2F: 5.8 PQ at ViT-S, 0.7 at ViT-g, 1.1 to 1.2 with DINOv2 or EVA-02 pretraining (large pretrained models make multi-scale unnecessary). COCO instance: M2F ViT-Adapter-L 640 gets 47.6 AP at 29 fps.
Cost with many queries: queries join the token sequence, so cost grows as (patches + queries)^2 only in the last L2 blocks.

How much was read: method, mask annealing and steps tables, sota_instance. Not read: the code.

By object size (supplement, supp:steps_detail, COCO instance masks, ViT-L 640, read 24 Dec 2026), all / large / medium / small, fps: ViT-Adapter + Mask2Former 47.6 / 73.2 / 53.4 / 23.4, 29; without the adapter small 22.7; without the pixel decoder 22.1, 62 fps; one feature size 21.4; EoMT 45.2 / 72.2 / 51.0 / 20.3, 128. Taking all the detail parts out costs small 3.1 and large 1.0. EoMT at 1280: 48.8 AP, 30 fps. 200 queries for panoptic and instance, masks at 1/4 upscaled from the 1/16 tokens alone. DINOv3 panoptic (repo/model_zoo/dinov3.md): S 47.2 at 246 fps, B 53.1 at 240, L 56.8 at 137, L 1280 px 58.9 at 33.
