# Fast Spatial Tracking with Visual Geometry Transformer (VGGTracker)

Source: CVPR 2026 (Huang et al., Huawei), no arXiv id found; paper and supplement PDFs in fst/source (paper.txt, p.txt). Code not released per a third-party page.

What it does

Pi3 backbone, then a dual-branch cross-attention decoder (global track embedding and per-frame embeddings) and FFN heads giving 2D, 3D and visibility for every frame at once. One pass, no depth, no pose optimization.

Query head (18 Dec 2026)

(a) Query: bilinear sample of patch features at the query pixel, from layers 4, 11, 17, concatenated and passed through an FFN. This is the global embedding; frame embeddings start as copies of it.
- "reshape the t-th frame's patch features ... before applying bilinear sampling at the query coordinate" (sec 3.2)
(b) Head: width 768, 12 heads. Global branch: multi-layer cross-attention (MLCA, one cross-attention per backbone layer, softmax-weighted) over all frames' features, then self-attention between all tracks. Frame branch: same, but attends only to its own frame. Cross-branch exchange after every stage. Number of decoder stages not stated in the text.
(c) Outputs per track and frame: 2D (classification logits over u and v plus soft argmax, TAPNext style), 3D in each frame's camera with log-depth (x, y, z), visibility. All frames at once.
(d) Cost (tab 2): 28 ms per frame at 512x294 with 50 tracks over 150 frames: 26.1 ms Pi3 backbone, 2.2 ms decoder. Training 50k iterations on 16 GPUs, 3 days, 1024 queries per clip.
(e) Ablation (tab 3, TAPVid-3D minival): rows (a) frame-branch only through (d) full dual branch with MLCA improve step by step; the text-extraction order of numbers is scrambled, so exact values per row were not read reliably. Final: AJ 19.0, ADP 28.9 (best 3D rows from 17.9 AJ, 27.5 ADP up to the full model). There is no local-patch ablation: the query uses a sampled feature, not an RGB patch.

Not checked: supplement beyond data pipeline, exact table 3 values.
