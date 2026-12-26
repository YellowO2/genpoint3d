# SuperDyn

Source: arXiv 2611.39972, TeX in source/. No code found. Read: method and main tables.

Learned superquadrics miss thin parts. Sampling points evenly per region and weighting the inside fixes it: thin-part recall 0.90 against SuperFlex's 0.44 on DT4D, 0.91 against 0.43 on Objaverse, at the cost of too much volume. Clean meshes of single things, not video.

For us: a warning that primitives do not by themselves save poles; the loss must weigh thin parts.
