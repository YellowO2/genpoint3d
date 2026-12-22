# PanSt3R

Source: arXiv 2506.21348 (ICCV 2025), TeX source read. https://arxiv.org/abs/2506.21348

Multi-view 3D panoptic segmentation. Frozen DINOv2 and frozen MUSt3R features feed a trained mask decoder (Sec 4: "The DINOv2 and MUSt3R backbones ... are initialized with their pretrained weights and frozen during the PanSt3R training").

- Table 4 (Sec 4.5), "Ablating the importance of 3D (MUSt3R) and 2D (DINOv2) features on the ScanNet++ validation set." Small 224 px model trained on ScanNet++ only. Columns PQ, PQ_th, PQ_st:
  - "3D + 2D & 50.4 & 45.4 & 61.1"
  - "3D & 46.4 & 40.7 & 58.8"
  - "2D & 35.7 & 28.4 & 51.9"
- Text: "We observe a clear complementarity effect between 2D semantic features of DINOv2 and 3D geometric features of MUSt3R. Without 2D features, the overall PQ drops by 4% while without 3D semantic features, it drops by 14.7%"
- The one direct test found of a frozen multi-view 3D model's features against frozen DINOv2 on an instance task: the 3D features alone beat DINOv2 alone, and both together are best. Multi-view input, so the 3D model sees all views while DINOv2 sees one image.

Training code (22 Dec 2026: configs/base.yaml, base_v2.yaml, model/mask_transformer.py)

- MUSt3R and DINO frozen; the decoder reads encoder, decoder and DINO features (2,816 channels) at 512 px; masked attention, 3 feature levels, learned upscaler.
- 2 to 5 random views, 10,000 samples x 200 epochs, colour jitter, crops, several aspect ratios, lr 1e-4, weight decay 0.05.
