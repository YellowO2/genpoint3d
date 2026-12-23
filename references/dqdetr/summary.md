# How many queries: BUTR and DQ-DETR

Boxes only, aerial pictures of tiny objects, up to over a thousand per picture. TeX read 24 Dec 2026.

BUTR (arXiv 2610.33430, dqbudget/source): is the gain of a changing number of queries from how many or from which? How many. Take the top K picture tokens as usual, K(x) = 2 x the sum over all tokens of their best class score (Sec. BUTR). Nothing learned. The sum follows the true count, Pearson 0.94 on AI-TOD-v2, 0.82 on VisDrone.

- Fixed top K in Dome-DETR-L, AI-TOD-v2 overall (inference-time ablation table): 100 gives 31.7 AP, 300 34.6, 600 35.0, 900 35.1, 1500 35.1.
- On the fullest pictures ("extreme" subset): 600 fixed gives 23.4, 1500 fixed 29.9, their changing number (1326 on average) 29.9. The rest of the pictures do not change.
- BUTR-L 35.7 AP at 316 queries on average, 20.9 ms on T4; D-FINE-L with 600 fixed 35.2, 20.3 ms. So fewer queries on average do not make it faster.
- Limit they name: the sum depends on the scale of the scores, so a new domain can shift it.

DQ-DETR (arXiv 2404.03507, ECCV 2024): a learned counter sorts the picture into up to 10, 100, 500 or more objects and uses 300, 500, 900 or 1500 queries. AI-TOD-V2 (Ablation:Diff_module) 25.9 to 28.1 with the count alone. Pictures over 500 objects (Ablation:Diff_cls): 14.7 against 13.5 with 900 fixed. The counter is right 94.6% overall, 56.6% over 500.

Not found: either idea with masks.
