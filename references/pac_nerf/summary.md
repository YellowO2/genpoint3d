# PAC-NeRF

Source: arXiv 2303.05512

What it does

Gradient fit of physics parameters from video.

Details, copied from the old README

- PAC-NeRF (arXiv 2303.05512, HTML): gradient fit with Adam, initial velocity from the first 2 to 3 frames, "warm start the optimizer after initial collision events, followed by an optimization over the entire sequence"; about 1.5 hours on one 3090; ground plane known.

For our design

Warm start after the first contacts, then the whole sequence.

How much was read

HTML (5 Dec 2026).
