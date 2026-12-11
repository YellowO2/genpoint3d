# Depth Pro 2

Source: Hu, Mihajlovic, Duong, Lipson, Dong, Delaunoy, Richter, Koltun (Apple), arXiv 2611.26603, 19 Nov 2026

What it does

Metric video depth in windows of N frames with overlap K, blended in the overlap. Chosen over Depth Anything 3 by our 50-clip check.

Details, copied from the old README

### Depth Pro 2 (read 5 Dec 2026)

Hu, Mihajlovic, Duong, Lipson, Dong, Delaunoy, Richter, Koltun (Apple), arXiv 2611.26603, 19 Nov 2026. Page: apple-aiml-research.github.io/ml-depth-pro-2. Read from the PDF text: all of the main text, Tables 1-6, Appendix B.1 and B.3 (Tables 8, 9, 12), E.2, E.3 (Table 20-22, Figure 10) and F. Skimmed: appendices A, C, D, E.1.

- Window study (E.3.1, Figure 10, 300-frame DynamicReplica at 720p, true focal length): N 1 to 64 with K 0 cuts jitter 0.860 to 0.280; N 8 gives over 85% of that cut. Full 300-frame pass: 0.279. Default N 16 / K 4: jitter 0.291, 21.7 FPS, 10 GiB, metric delta1 99.2. Best seen 0.269 (N/K 48/24, 64/32, 96/48). Overlap lowers jitter and leaves depth accuracy about unchanged. Unbuffered cache C 16 gives 0.300, flat from C 32 (0.289); we recommend C 16.
- Metric accuracy (Tables 2, 3, 8, 9, H+): delta1 is the share within a factor 1.25, so it is a loose bar. Indoor delta1, true focal / predicted: iBims 94.4 / 86.6, Middlebury 73.9 / 79.1, Booster 65.7 / 43.1, HAMMER 89.4 / 86.3, ETH3D 97.8 / 91.8. Video, 50-frame clips: KITTI 98.1, Sintel 51.2, Spring 51.7, DyDToF 86.2. AbsRel indoor: iBims 0.086, HAMMER 0.127, ETH3D 0.093, Middlebury 0.210, Booster 0.230; Sintel 0.338. ARKitScenes validation delta1 92.4 (Table 21). No ADT, Aria or egocentric set; no near-range (0.3-0.6 m) breakdown.
- Temporal consistency (F.1, Table 5): jitter is the mean frame-to-frame change of the log-depth error along true point tracks, after one scale and shift per video. H+ gets 1.39 Sintel, 0.86 Spring (best of 25). It is a per-step change, not a drift measure. Table 12 (TAE, ScanNet 170 frames) uses N 64 / K 32.
- Scale over a long video: buffered clips are processed independently and blended linearly in the overlap (3.3). Nothing enforces or tests one scale across a 300-frame video; E.3 reports only jitter and delta1 (98.8 to 99.3).
- Geometry: training uses a multi-view consistency loss with true poses (3.2), but the model takes no camera pose or motion input. It sees only frames, cross-frame attention and a focal length. Dropping cross-frame links raises jitter 0.24 to 0.84 (Table 20).
- Limits: the paper has no limitations section. It notes that long-clip jitter gains stop at N 64, that TAE is unreliable on sparse depth (B.3), and that it is less accurate without the true focal length (Table 2).

- Baselines (Tables 2-5, 8-12): VGGT-1B, VGGT-Omega (VGGT-Ω-1B), Pi3 (not Pi3X), DA3-NGL, Video Depth Anything (VDA-L) and MapAnything are in. MegaSaM is not. Metric tables 2, 3, 8, 9 have no fit and use true focal; only DA3-NGL and MapAnything of these appear there, VGGT, VGGT-Omega, Pi3 and VDA are only in relative tables (4, 5, 10-12), and the paper does not say why. Table 3 / 9 (50 frames, true focal) delta1 / AbsRel, DA3-NGL vs H+: KITTI 95.7 / 0.098 vs 98.1 / 0.090; Sintel 30.3 / 0.525 vs 51.2 / 0.341; Spring 16.9 / 0.531 vs 51.7 / 0.259.
- Consistency, one scale and shift per video, Sintel / Spring jitter x100 (Table 5): H+ 1.39 / 0.86; VGGT-Omega 2.36 / 0.99; Pi3 2.13 / 1.04; VGGT 2.61 / 1.02; DA3-NGL 2.47 / 1.16; VDA-L 2.55 / 0.88. Table 12 TAE (Sintel, Spring, ScanNet, Bonn, KITTI): H+ 2.05, 0.90, 0.51, 3.61, 4.04; VGGT-Omega 9.99, 0.95, 0.54, 3.61, 3.45; VGGT 4.65, 0.91, 0.46, 3.07, 3.68. Table 11 (per-frame affine fit, delta1 Sintel): H+ 88.8, VGGT-Omega 83.7.
- Protocols differ: our Sintel AbsRel 0.338 is metric, no fit, 50 frames (Table 8). VGGT-Omega's 0.094 is after a per-sequence scale fit. They are not comparable; a fit removes the scale error that the 0.338 contains. The paper has no per-sequence-fit AbsRel table.

Quotes: "we recommend 16-frame clips with an overlap of 4 frames as the default" (E.3.1). "Overlap reduces jitter while leaving depth and boundary accuracies largely unchanged" (E.3.1). "we fit one scale and shift per video" (F.3, for jitter). "we blend the two predictions with weights that change linearly" (3.3). "omit any encoding of frame order" (3.1). "depth accuracy is largely unaffected" (E.3, by clip length).

For our 1% bar: the paper tunes N and K for jitter, about 0.3% per frame step after a per-video fit, and says N and K barely change accuracy, so larger windows will not fix a 2-8% scale wander. Its accuracy is delta1 (25%) and AbsRel of 0.09-0.23 on indoor sets, and it never tests scale held over clips, so a 1% bar needs our own correction (scale from the room or from other points) on top.

For our design

The last paragraph says what it means for our 1% bar: a correction of our own is needed on top.

How much was read

From the PDF text: all of the main text, Tables 1-6, Appendix B.1 and B.3 (Tables 8, 9, 12), E.2, E.3 (Table 20-22, Figure 10) and F. Skimmed: appendices A, C, D, E.1 (5 Dec 2026).
