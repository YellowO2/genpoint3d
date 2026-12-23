# He 2023, Deeply Unified Depth-aware Panoptic Segmentation (23 Dec 2026)

arXiv 2307.14786, ICCV 2023. TeX read.

What it is: each object query gives both the object's mask and its depth. The depth features also get a pull inside an object and a push across its border.

- Cityscapes-DVPS ablation, AbsRel: one shared depth map 0.087; depth per object 0.068; with a backup query 0.065; with the pull and push 0.064; with depth guiding the masks too 0.063.
- The pull and push alone, in a separate table: 0.132 to 0.117.
- No score per class or on thin things.
