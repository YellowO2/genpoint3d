# GTR, with EdgeCrafter's ECInsSeg: the fastest instance masks of 2026

GTR arXiv 2609.26590; EdgeCrafter arXiv 2603.18739 (TMLR 2026, edgecrafter/source). TeX read 24 Dec 2026. Things only.

Both read 640x640 with 300 queries. GTR starts them from the top-scoring encoder places (X_suppl). EdgeCrafter's mask head, "following MaskDINO and RF-DETR": the 1/8 feature map resized to the mask size, one depthwise convolution, a light MLP, dot with each query. GTR's text does not describe its own mask head. Training on COCO: GTR 30 epochs after a 300 epoch distilled backbone; EdgeCrafter 74/62/50/50 (S/M/L/X, its detector protocol).

COCO masks at one speed test (GTR, tables/coco_instance_segmentation_layout.tex, RTX 4090, FP16):

| model | ms | AP | small |
| --- | --- | --- | --- |
| GTR S / M / L / X | 1.47 / 1.81 / 2.25 / 2.47 | 45.0 / 47.7 / 49.5 / 49.8 | 23.8 / 27.7 / 28.5 / 28.5 |
| YOLO26-Seg S / M / L / X | 1.16 / 2.00 / 2.60 / 4.14 | 40.0 / 44.1 / 45.5 / 47.0 | 21.0 / 25.6 / 27.1 / 29.7 |
| ECInsSeg S / M / L / X | 1.76 / 2.25 / 2.87 / 3.14 | 43.0 / 45.2 / 47.1 / 48.4 | 20.8 / 22.9 / 24.8 / 26.3 |
| RF-DETR-Seg X | 3.31 | 48.8 | 30.6 |

Picture size, detection boxes, GTR-S (tab:ablation_resolution): 640 / 1024 / 1280 gives small 36.4 / 42.1 / 42.4, large 70.2 / 70.4 / 70.0, 1.23 / 1.84 / 2.53 ms.

How much was read: segmentation, resolution and training parts. No code read.
