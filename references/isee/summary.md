# iSEE

Source: arXiv 2610.01201 (INSAIT, ICLR 2027 submission). Code MIT, insait-institute/iSEE, with a checkpoints folder.

What it does

Self-supervised video slots (SAVi style, predictor then corrector each frame) on a frozen DINOv2 ViT-S/14. Each slot is split into an appearance stream (60 dims) and a position stream (4 dims). The attention logit of a patch for a slot is an appearance term plus a position term, so a slot claims patches that look like it and lie near where it is. When the slot's attention falls against its own past, it holds its appearance and a learned walker moves its position, trained only on where the object reappears.

Key numbers

- LA-CATER static: the reappearing object returns to its own slot after 86% of occlusions, SlotContrast 32% (abstract; re-id table in 04_experiments.tex, columns by occlusion length, 95.1 for the shortest).
- Position while hidden: within 4.1 mAP of the label-trained RAM (abstract).

For our design

- An answer to "global slots do not follow objects": give each slot an explicit position that biases its attention to nearby patches, and keep it per frame with a predictor, rather than one global query for the whole clip.
- 2D only, no pose, no depth; the position-term idea is what to take.

Read: method, experiment tables headers. Not read: supplement, code.
