# LayoutVLM

Source: arXiv 2412.02193, CVPR 2025, TeX in source/. Read: experiments and ablation tables.

From text, not a photo. The model writes rough places and relations (against wall, on top, align with, point towards, distance); a solver joins them. Relations that disagree with the rough places are dropped.

Numbers (table pretrained_ablation, score 0 to 100): all 58.8, places only 6.7, relations only 41.0, no agreement check 46.4. Table finetuning_ablation: LLaVA taught on relations 39.5, on numbers 6.8. Most of the gap is staying in the room (94.9 against 14.1), collisions 81.8 against 75.8.
