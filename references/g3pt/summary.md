# G3PT (arXiv 2409.06322), scaling of an autoregressive 3D generator

Point cloud to multi-scale discrete tokens (cross-scale querying transformer), GPT-style next-scale prediction, image conditioned. Largest model 1.5B.

Key numbers
- Fig scaling: test cross-entropy falls as a power law with parameters (0 to 1.5B, in billions). Only a plot, no table of values in the TeX.
- Comparison table: the 1.5B model beats LRM-family baselines (CRM, LGM) on all metrics (Experiments).
- Quote (Intro): "for the first time in 3D generation, scaling up G3PT reveals distinct power-law scaling".

For us: the power law is loss on its own token stream, parameters only, data held fixed; it says nothing about 6.5M nets or small data. Weak evidence; 2024, so also old.

Read: intro, experiments text, scaling paragraph. Not read: method, appendix.
