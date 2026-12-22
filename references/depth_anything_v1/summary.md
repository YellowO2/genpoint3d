# Depth Anything v1

Source: arXiv 2401.10891 (CVPR 2024), TeX source read. https://arxiv.org/abs/2401.10891

Read for: does depth training keep the semantics of the DINOv2 it starts from.

- Table 11 (table/dinov2_downstream.tex), "Comparison between the original DINOv2 and our produced encoder in terms of downstream fine-tuning performance." Fine-tuned per task, not a frozen probe.
  - "DINOv2 & 0.066 & 0.973 & 0.058 & 0.971 & 58.8"
  - "Ours & 0.056 & 0.984 & 0.046 & 0.982 & 59.4"
  - Columns: NYUv2 AbsRel, d1, KITTI AbsRel, d1, ADE20K mIoU.
- Sec 4 text: "our encoder performs better than the original DINOv2 encoder in both the downstream metric depth estimation task and semantic segmentation task."
- The semantics are kept on purpose. Sec 3 adds a feature alignment loss to a frozen DINOv2, with a tolerance margin, because "semantic encoders like DINOv2 tend to produce similar features for different parts of an object, e.g., car front and rear. In depth estimation, however, different parts or even pixels within the same part, can be of varying depth."
- Table 9: L_feat improves AbsRel on all six depth sets (KITTI 0.081 to 0.076, NYU 0.048 to 0.043).
- So a plain depth fine-tune without this loss is not tested here against DINOv2 on segmentation.
- Depth Anything v2 (2406.09414) App. B.1 Table 8 reports Mask2Former fine-tuned mIoU (Cityscapes 85.6, ADE20K 58.6 for Large) with no DINOv2 row. DA3 and Depth Pro report no segmentation (through a Sonnet agent, main text only).

Depth and segmentation together

arXiv 2401.10891, CVPR 2024. Read 22 Dec 2026 for one question: does teaching depth and segmentation together help depth?

- Tried and did not help (section 3.3): a shared encoder with a depth decoder and a segmentation decoder, labels of 4K classes made by RAM, GroundingDINO and HQ-SAM. Their guess at the reason: turning the image into class names throws away too much, so masks add little to an already strong depth model.
- What helped instead: keeping the depth encoder's features close to a frozen DINOv2's (cosine, no loss once similarity is over 0.85, because parts of one object lie at different depths). AbsRel 0.081 to 0.076 on KITTI, 0.048 to 0.043 on NYUv2 (Table 9, read through a page summary, not checked against the table).
- Against it: OCH3R's ablation, where object coordinates and category heads help depth a lot, on tabletop and indoor data (och3r/summary.md).
