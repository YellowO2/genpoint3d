# MINDI, and kind plus which one in a pixel's features (23 Dec 2026)

arXiv 2612.06304, December 2026 preprint. TeX read (intro, method, main tables); no code link found.

What it is: DINOv2 or DINOv3 fine-tuned so that one half of each patch's numbers says the kind and the other half says which object. The kind half is held to the frozen original by distillation. The object half is trained on COCO instance masks: patches of one object pulled together, patches of others pushed apart, 3 times harder when they are the same kind. 20 epochs on 4 GPUs.

- The gap: "recognizing several objects as cars does not establish which patches belong to each car."
- Telling objects of one kind apart, given true class masks and the true count (tab:instance-generalization-compact, ARI, DINOv3-L to MINDI-L): COCO 38.5 to 87.2, Cityscapes 37.8 to 87.3, kinds never trained on (LVIS novel) 53.2 to 73.9.
- Kind (tab:semantic-preservation-compact, mIoU, same pair): COCO 56.8 to 58.8, Cityscapes 68.3 to 67.6, LVIS novel 18.8 to 15.9. DINOv3-B on Cityscapes loses more, 65.8 to 55.6.
- Two halves or one shared set (tab:representation-view-ablation, VOC, DINOv3-B): halves 69.5 mIoU and 90.8 ARI; both losses on the same numbers 52.3 and 90.1; the original 74.7 and 39.7.
- No depth and no geometry anywhere. Nothing on thin things.

## All papers of this question together

Ways to hold both:

| way | who |
|---|---|
| two vectors a pixel, each with its loss | MINDI, EPS3D, UNITE |
| one vector for which object, trained beside depth | IGGT |
| the object pull and push on the depth decoder's own features | He 2023, RoSAMDepth |
| kind only | X-Distill, FF3R |

Does it help depth, same network with and without:

| paper | what was added | AbsRel |
|---|---|---|
| He 2023, Cityscapes-DVPS | depth predicted per object | 0.087 to 0.068 |
| He 2023, same | object pull and push on depth features, in the full model | 0.065 to 0.064, 0.063 with the reverse one too |
| X-Distill, KITTI | depth must be readable as 4 groups | 0.110 to 0.106; with 19 classes 0.110 |
| UNITE, ScanNet | kind features, tuning beside depth | 0.256 to 0.251 |
| RoSAMDepth, nuScenes | object pull and push on depth features | night 0.1673 to 0.1667, rain 0.1249 to 0.1236 |
| IGGT, against VGGT, not a controlled test | which-object features, more data | ScanNet 1.84 to 1.90 (worse), ScanNet++ 2.75 to 2.61 |

EPS3D, SegVGGT, MINDI and FF3R do not test it. Against it: Depth Anything v1 section 3.3 and 2501.12824 (aux_depth/summary.md).

Thin things: no paper scores them with and without. RoSAMDepth, X-Distill and MGNiceNet show pictures only.
