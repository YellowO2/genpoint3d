# Stream3D

Source: arXiv 2605.21472, https://arxiv.org/abs/2605.21472, project page stream-3d.github.io. NeurIPS 2026 submission. Code not stated.

What it does

Training-free streaming wrapper around SAM 3D Objects or TRELLIS.2: keeps a fixed number of the most informative past frames as extra conditions, chosen per token by an evidence score.

Verbatim

- Abstract: "\method{} achieves this by maintaining a compact evidential memory, which selectively caches the most informative historical frames based on a proposed evidence score mechanism."
- Sec 3: "By retaining only compact evidential memory rather than latent states, Stream3D achieves stable long-horizon generation with a constant memory footprint."
- Sec 3: "During the streaming process, each token's top-$D$ list is updated by merging in the new candidates from newly arriving frames."
- Sec 3: "We extend view-conditioned 3D generators, SAM~3D~Objects~\cite{chen2025sam} and TRELLIS.2~\cite{trellis2} --- to handle long streaming inputs without retraining"

Result on DTC, from SAM 3D-Video Table 2 (2612.12129): F@1 62.5 ±6.8, below SAM 3D-Video 67.2 and MV-SAM3D 70.6.

For our design

The memory is a cache of frames, not a compressed code.

How much was read

TeX: abstract and the memory part of Sec 3 (17 Dec 2026). Own tables not read.
