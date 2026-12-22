# Depth Anything

arXiv 2401.10891, CVPR 2024. Read 22 Dec 2026 for one question: does teaching depth and segmentation together help depth?

- Tried and did not help (section 3.3): a shared encoder with a depth decoder and a segmentation decoder, labels of 4K classes made by RAM, GroundingDINO and HQ-SAM. Their guess at the reason: turning the image into class names throws away too much, so masks add little to an already strong depth model.
- What helped instead: keeping the depth encoder's features close to a frozen DINOv2's (cosine, no loss once similarity is over 0.85, because parts of one object lie at different depths). AbsRel 0.081 to 0.076 on KITTI, 0.048 to 0.043 on NYUv2 (Table 9, read through a page summary, not checked against the table).
- Against it: OCH3R's ablation, where object coordinates and category heads help depth a lot, on tabletop and indoor data (och3r/summary.md).
