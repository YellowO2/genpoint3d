# Memorization in 3D Shape Generation (arXiv 2512.23628, Dec 2025)

Controlled study with a Hunyuan3D-2.1-style Vecset diffusion model on a 16-class, 50K-object subset (Experiments, setup).

Key numbers
- Model sizes (Appendix, Table model_configs): small 80M, baseline 323M, large 1.5B.
- Appendix sanity checks: larger dataset gives less memorization; larger model gives more memorization (Figures dataset_probing, size_probing, values only in plots).
- Quote (Appendix, size check): "the small model fails to generate high-quality shapes", high FD on both train and test.
- Older models trained on one ShapeNet category memorize; large-scale ones generalize (Table in the memorization section).

For us: the opposite regime. Our net does not memorize (train IoU equals val IoU); this paper's small model also fails on both train and test, which is the underfit side of the same trade. It gives no completion numbers.

Read: abstract, intro, setup, results text, model-size appendix.
