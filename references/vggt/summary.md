# VGGT

Source: arXiv 2503.11651 (VGGT, Oxford and Meta). TeX in vggt/source.

What it does

Feed-forward transformer (frame attention and global attention over all patch tokens) that predicts cameras, depth, point maps and dense tracking features. Tracks come from a separate CoTracker2-style module run on the dense features.

Query head (18 Dec 2026)

(a) Query: the query point's feature is bilinearly sampled from the query frame's tracking feature map.
- "the feature map T_q of the query image is first bilinearly sampled at the query point y_j to obtain its feature" (sec 3, Tracking)
(b) Head: the DPT head outputs a dense feature map T_i per frame; the CoTracker2 architecture then correlates the sampled feature with every other frame's map and applies self-attention layers.
- "This feature is then correlated with all other feature maps T_i ... processed by self-attention layers" (sec 3, Tracking)
Number of layers and iterations are not stated in the text; CoTracker2 is iterative.
(c) Outputs: 2D point in every frame (any frame order) and visibility (BCE loss). No 3D track is output by this head; the point maps are separate.
(d) Cost: tracking loss weight 0.05; no per-query speed or head parameter count given for the track head (runtime_mem.tex is for the backbone).
(e) Ablations: tab:multitask only says that training with the track loss improves ETH3D point maps; no head ablation. Tab tab:tab_tapvid: CoTracker with VGGT features, RGB-S AJ 72.1, delta_avg 84.0 (CoTracker alone 67.4, 78.9), DAVIS AJ 64.7 (61.8), Kinetics AJ 57.2 (49.6).

Not checked: supplement for tracker details, code.
