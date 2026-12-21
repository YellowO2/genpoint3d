# Benefit from Reference: Retrieval-Augmented Cross-modal Point Cloud Completion (arXiv 2507.14485, 2025)

Partial point cloud plus image; retrieve one similar shape (CLIP of the image, or ULIP of the partial points, from a library built on ShapeNet and Objaverse with 12 renders each) and fuse its features by cross-attention into the decoder (PRAG). Features, not a deformed mesh.

Key numbers (CD-l1 x1000, lower better; F-score@1%)
- Table results, 8 ShapeNet classes: AdaPoinTr 2.423 / 0.705, XMFNet 1.443 / 0.796, EGIINet 1.211 / 0.836, ours 0.988 / 0.889.
- Unseen 5 classes (Table unseen_results): EGIINet 2.354 / 0.750, ours 1.834 / 0.822.
- Ablation (Table AblationStudyImproved, XMFNet baseline 1.443): plain retrieval cross-attention 1.361; needs aligning encoder 1.314 and a gate for irrelevant parts (SACG) 1.144; full 0.988.
- Quote (ablation): "differences of pose and structural between the retrieved reference and input limit the generation quality".

For us: retrieval alone gives little (1.443 to 1.361); the gain comes from aligning the reference to the input. The library overlaps the test classes (ShapeNet), so the unseen-class numbers are the honest ones. Needs a shape library and a retrieval key; ours would be 7K objects.

Read: method, results, ablation tables. Not read: appendix.
