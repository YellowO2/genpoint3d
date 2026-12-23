# ViTMatte (arXiv 2305.15272), and how others give a 16 px ViT its fine edges back

Read 23 Dec 2026: method, ablations, modeling/decoder/detail_capture.py. MIT, code and weights out.

The way: a small stack of convolutions on the picture gives maps at 1/2, 1/4, 1/8 (48, 96, 192 channels), the picture itself is the 1/1 map. The last ViT map (1/16) is upsampled by 2 four times; at each step the map of that size is concatenated and one 3x3 convolution mixes them. Four steps, 256, 128, 64, 32 channels.

- Against a pyramid made only from the ViT's last map (ViTDet's way): SAD 28.59 to 27.24, parameters 31.5 to 25.8M, FLOPs at 2048 px 5.81 to 1.69T (table tab:sfp).
- Without it, edges look over-smoothed (text and figure). It is matting with a trimap given, not objects told apart.

The same idea elsewhere:

| who | how the picture comes back | effect alone |
| --- | --- | --- |
| SAM 2 | encoder maps at 1/4 and 1/8 added in the mask decoder's upsampling | no with and without table |
| DINOv3 7B, frozen | ViT-Adapter without the injector: picture convolutions plus ViT layers 10, 20, 30, 40, then Mask2Former | none given |
| ViT-Adapter | picture convolutions added to the ViT | mask AP 37.1 to 38.0 by adding, 39.9 with attention both ways (tab:ablation_component) |
| DEIMv2 (DINOv3) | convolutions at 1/8, 1/16, 1/32 concatenated with ViT layers 5, 8, 11 | no ablation; small AP 31.4 against 30.4 for DEIM-S, the authors say small objects stay about the same |
| EoMT, removing things | without ViT-Adapter | small AP 23.4 to 22.7, large 73.2 to 72.7 (supplement); without pixel decoder too 22.1, without multi-scale too 21.4 |
| SAM 3 | nothing: pyramid from the last ViT map, added step by step | - |

Learned upsamplers guided by the picture: AnyUp needs 12.9 GB for one backward pass at 448 px (A100, its appendix table). On Cityscapes from 28 to 448, NAF 67.02 mIoU, plain bilinear 66.63, AnyUp 62.04 (NAF's table, RADIOv2.5-B).
