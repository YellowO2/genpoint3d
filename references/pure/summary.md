# PURE (arXiv 2610.14698, October 2026)

Fine-tunes VGGT, Pi3 or DA3 for moving scenes on videos with no true depth: MoGe's single-image depth teaches local shape only, matched points on the static part teach the camera. Sets with truth (four synthetic ones and Waymo) are mixed in against forgetting.

Why it matters here (section Relative Local Geometry Optimization): teaching the depth directly gives layers, because "monocular object-wise depth scales may vary significantly across frames". So the teacher's scale is thrown away, in two losses:

- Order: for sampled pixel pairs, which one is nearer.
- Local: in small balls, match the teacher's points after solving that ball's own scale and shift (MoGe's loss).
- The rays come from the network before fine-tuning, the depth from MoGe, because their focal lengths disagree.

Key numbers (AbsRel, scale-only alignment, tab:videodepth, in the order Sintel, Bonn, KITTI, DyCheck)

- Pi3: 0.230 to 0.212, 0.049 to 0.043, 0.038 to 0.039, 0.048 to 0.049.
- DA3: 0.236 to 0.224, 0.047 to 0.045, 0.058 to 0.048, 0.053 to 0.040.
- VGGT: 0.279 to 0.220, 0.058 to 0.045, 0.062 to 0.040, 0.134 to 0.062.
- On DyCheck, VGGT, scale and shift (tab:ablation_dycheck): without the local loss 0.075, without the order loss 0.062, both 0.055.

Pi3's fine-tuning was unstable with "grid-like artifacts" until its pixel-shuffle head was replaced by a convolutional one (Model Training).

For us: the gain on Pi3, the nearest to our trunk, is small and mixed, and nothing is scored on moving objects alone or on wobble between frames. Not shown to fix our wobble. The warning is useful: a single-image depth model as teacher brings a different scale per object per frame.

How much was read: method, all tables. No code link found.
