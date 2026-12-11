# PointZero

Source: arXiv 2609.19142 (NeurIPS 2026). Project pointzero-wm.github.io. Dataset, checkpoints and recipe said to be released.

What it does

3D point track completion as pretraining for a world model: from one RGB-D frame and a few complete 3D tracks, predict the 3D tracks of all observed points over the next 10 frames. One diffusion transformer outputs the whole future path of each point at once.

Key numbers

- Its own synthetic set, rigid objects, mean distance error at the last frame: PointZero flow matching mean of 10 samples 27.3 cm, regression 32.1 cm, best of 10 samples 19.9 cm; step-by-step particle models (GBND, ParticleFormer, PGND, PTv3) 62 to 156 cm on the same data (Table results_synth).
- Deformable and articulated objects are much easier than rigid tossed ones in the same table (3.6 cm and 2.4 cm).

Quotes

- "a flexible but expressive transformer, generating entire motion sequences, is highly performant" (Results)

For our design

Two points. Predicting the whole path at once beat step-by-step particle models by a wide margin on their data. The mean of several sampled futures beat one regressed future, and best of several was far better: the same pattern as our averaged and picked engine versions. Robot scenes, fixed camera, 10 frames; not a tracker.

How much was read

TeX: abstract, methods, results section start, Table results_synth. Not read: real results, ablations, appendix.
