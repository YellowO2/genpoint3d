OSTrack (arXiv 2203.11991): one-stream ViT tracker, crop around the last box.

Crop: search region is the box expanded by a factor 4 (template factor 2). Sizes 128 template / 256 search, and 192 / 384 for the large model (supp.tex, implementation details).
Small objects: no special trick; early candidate elimination drops background tokens to save cost.
Read: supp.tex only. No code read.
