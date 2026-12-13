LoRATv3 (arXiv 2612.00520): single-object tracker, one-stream ViT, crop around the last box, with a foveated resize of the search region.

Crop or whole image: crop (search region around the previous box). Region ablation (B224, no window penalty, SUC on LaSOT / VastTrack): uniform a=4 62.15 / 33.99; uniform a=8 72.07 / 38.75; ZoomTrack-style 73.62 / 40.20; smooth warp 73.96 / 41.79; foveated 74.74 / 42.14 (tabs/region.tex).
Totals (sec 4, tabs/ladder.tex): B224 72.0 to 74.7 on LaSOT, with relocation 76.1; L378 76.1 to 76.9, with relocation 78.1. 591 fps, 25.2 GMACs.
Small objects: a wider region (a=8) with the same tokens first loses detail, so the foveated resize keeps the centre dense while covering the larger area. This is the direct evidence that a wide crop with a non-uniform resize beats a plain tight crop.
Cost: single object only.
Read: arxiv.tex, sec/3_method, sec/4_experiments, tabs/region.tex, tabs/ladder.tex. No code read.
