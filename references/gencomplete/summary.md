# GenComplete

Source: arXiv 2612.09978 (Dec 2026, TUM), TeX in source/. GitHub ychgoaround/GenComplete: README only, code "coming soon".

What it does

Completes partial RGB-D or laser scans of rooms on GenRecon (a TRELLIS.2 scene model), LoRA rank 8 on the frozen base.

How the scan conditions it

- Stage 1 (cells): the scan through the frozen SS encoder, plus 4 evidence channels per cell (occupied indicator; occupied, unknown and free fractions), added through zero-init per-block projections.
- Stage 2 (numbers): scan latents plus a mask; only the scan branch is trained.
- Laser scans: a hard rule removes cells seen empty and adds every cell the scan surface touches.

Cost: 85k + 100k + 20k steps, batch 8. 12 steps, CFG 7.5; 7.8 to 10.4 min per ScanNet++ room.

Numbers: laser scans CD-L1 2.66 cm, F@2cm on unseen parts 49.2 against SG-NN 23.8.
