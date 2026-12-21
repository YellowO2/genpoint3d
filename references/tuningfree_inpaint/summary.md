# Tuning-free amodal segmentation by inpainting (arXiv 2503.18947, AAAI 2026)

No training: a public inpainting model (SD1.5, SD2, SDXL inpaint, FLUX.1-schnell) fills the convex hull of the visible object; inpainted objects tend to come out whole; SAM then gives the whole mask.

- The object's pixels with noise s=0.3 on a blurred background from its colour histogram; at every step pixels outside the mask may change too (leakage), so the object can grow past the hull; mask-CFG.
- 20 steps; SD2 0.3 s and 3.7 GB, against pix2gestalt 5.7 s and 15.3 GB.
- mIoU table: pix2gestalt COCO 82.9, BSDS 80.8, KINS 39.2, SAILVOS 52.3; ours SDXL 82.7, 75.6, 60.4, 63.5. Weaker in pix2gestalt's own domain, much better outside it.
- "inpainted objects tend to be complete objects without occlusions" (Sec. 3).
- No code; no other paper's table found.

For us: a big generator trained on whole objects already holds the prior, so out of its training domain using it as is beats a model fine-tuned on pasted pairs.

Read (by a sonnet agent): method, experiments, miou and run_stats tables of main.tex.
