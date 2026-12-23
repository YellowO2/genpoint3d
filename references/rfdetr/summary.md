# RF-DETR and RF-DETR-Seg

arXiv 2511.09554, ICLR 2026; code roboflow/rf-detr (repo/). Read 24 Dec 2026 for its masks. Things only.

Slots: two-stage. The top-scoring picture tokens of the encoder (highest class score) start the queries (repo/src/rfdetr/models/transformer.py 343-379). 100 to 300 of them. The lowest can be dropped at test time by encoder score (appendix, query_decoder).

Masks (repo/src/rfdetr/models/heads/segmentation.py): one feature map resized bilinearly to 1/4 of the picture, one depthwise 3x3 block per decoder layer, 1x1 projection, dot with each query plus a bias. No picture branch, no several sizes. Backbone DINOv2-S, patch 12. Pretrained on Objects365 with SAM 2 masks as labels.

COCO masks (tab:coco_seg, tab:coco_seg_scale), T4:

| size | picture px | queries | ms | AP | small | medium | large |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N | 312 | 100 | 3.4 | 40.3 | 16.3 | 45.3 | 63.6 |
| S | 384 | 100 | 4.4 | 43.1 | 21.9 | 48.5 | 64.1 |
| M | 432 | 200 | 5.9 | 45.3 | 25.5 | 50.4 | 65.3 |
| L | 504 | 300 | 8.8 | 47.1 | 28.4 | 52.1 | 65.6 |
| XL | 624 | 300 | 13.5 | 48.8 | 30.6 | 53.3 | 65.9 |
| 2XL | 768 | 300 | 21.8 | 49.9 | 33.9 | 54.1 | 65.7 |
| Max | 890, patch 10 | 300 | 95.6 | 50.5 | 34.6 | 54.2 | 65.4 |

From 312 to 768 px small doubles and large gains 2. The sizes also differ in queries and decoder layers. The supplement says the score follows the number of places looked at (picture size over patch). L has 300 queries in the paper and 200 in the code.

How much was read: segmentation tables, supplement configs, the head and query selection code. Not read: the architecture search in depth.
