VidEoMT (arXiv 2602.17807, TU/e, CVPR 2026, code out: tue-mps/videomt, cloned at repo/).

Read type: whole image, as EoMT. Encoder-only ViT; 200 queries enter the last blocks with the patch tokens. No separate tracker: query propagation carries the previous frame's output queries and query fusion makes Q_t = Linear(Q_{t-1}) + Q_lrn. Training: Mask2Former losses plus DVIS++ first-appearance matching; 5-frame clips; 160k iterations on YouTube-VIS + OVIS, 40k on VIPSeg. Failure: long occlusions.

Ablation from CAVIS (YouTube-VIS AP / GFLOPs / fps): CAVIS 68.9 / 838 / 15; EoMT segmenter 68.1 / 699 / 42; no context-aware 68.4 / 581 / 72; no re-ID 68.0 / 580 / 74; no tracker 61.3 / 565 / 162; with propagation +2.6 AP; with fusion 68.6 / 566 / 160. The fps gain far exceeds the FLOPs gain.
VIPSeg val VPQ / STQ / GFLOPs / fps: VidEoMT 55.2 / 48.9 / 1897 / 75; DVIS++ ViT-L 56.0 / 49.8 / 2290 / 13; CAVIS 56.9 / 51.0 / 2612 / 10; DVIS-DAQ 57.4 / 52.0 / 2315 / 4.
YouTube-VIS 2022 AP long: VidEoMT 42.6 / 161 fps; DAQ 42.0 / 10; CAVIS 39.5 / 15. OVIS AP / GFLOPs / fps: VidEoMT 52.5 / 934 / 115; DAQ 54.3 / 1173 / 8; CAVIS 53.2 / 863 / 15; DVIS++ 49.6 / 868 / 17.
Cost with many queries: no per-query image read cost beyond the joint attention; the tracker is gone.

How much was read: tables and method in TeX. Not read: the repo code in depth (no attn_mask code seen).

Training config, code (22 Dec 2026): COCO images made into pseudo videos, mixed 1:1 with OVIS; sizes 320 to 640, random crops, flip; 5 frames; 160k iterations, batch 8; backbone trained with layer decay 0.6; weights class 2, mask 5, dice 5.

Picture size at test (24 Dec 2026): short side 360 on VIPSeg, 448 on YouTube-VIS with ViT-L; 200 queries. The supplement shows it failing on long hiding and on new objects appearing.
