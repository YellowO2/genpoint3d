OMG-Seg (arXiv 2401.10229, NTU S-Lab / lxtGH, CVPR 2024; repo lxtGH/OMG-Seg has demo and docs only, no training code seen).

Read type: Mask2Former decoder, masked cross-attention with multi-scale features. For video, pyramid features of all frames are concatenated along time with 3D position embeddings and the same masked cross-attention is used (a whole-clip masked read). Interactive prompts skip self-attention between queries. Backbone: frozen CLIP ConvNeXt-L (or XXL), pixel decoder with deformable attention as adapter. One decoder for image, video, interactive and open-vocabulary tasks.
Numbers: frozen ConvNeXt-L gets 53.8 PQ on COCO and ConvNeXt-XXL 55.4 (4_exp.tex main table); in the joint-training table it sits at or below the single-dataset baseline on video columns. Not a VIPSeg/OVIS leader in 2024 to 2026.
Small objects and cost: not addressed.

How much was read: method TeX and the main tables by grep.
