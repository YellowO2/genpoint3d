VOS-Agent (2608.12721, 1st on MOSEv2 at LSVOS 2026). Training-free pipeline on SAM3: a router by first-frame mask area ratio sends tiny targets to SUTrack (single-object tracker with a template crop plus a local search-region crop); its box is injected into SAM3 as a prompt. A semantic agent handles the rest.
Ablation (MOSEv2 test J&F): SAM3 62.49; plus routing and semantic agent 67.07; full 69.82. The tiny-object SUTrack route gives +2.75.
Crop vs whole: crop only for tiny objects, through the external tracker; SAM3 itself reads the whole 1008 frame. Cost: routing means only tiny objects pay for the second tracker.
Code release not checked. Read: main.tex.
