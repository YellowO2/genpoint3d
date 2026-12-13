CAVIS (arXiv 2407.03010, Seung-Hun-Lee/CAVIS, code out, cloned at repo/).

Read type: Mask2Former segmenter (masked attention); the tracker is DVIS-style on queries. The extra: a context-aware feature per instance. Surrounding feature = mean of an average-filtered (9x9) feature map over the boundary pixels of the predicted mask (Laplacian of the mask), concatenated with the query and passed through an MLP. This is a mask-pooled local read of the feature map, taken only at boundary, used for matching not for segmenting. Context-aware cross-attention uses these as query and key, query embeddings as value. A contrastive loss on them.

Numbers (from VidEoMT tables): YouTube-VIS 68.9 AP, 358M params, 838 GFLOPs, 15 fps; OVIS 53.2 AP, 863 GFLOPs, 15 fps; VIPSeg VPQ 56.9 / STQ 51.0, 2612 GFLOPs, 10 fps. YouTube-VIS 2022 AP long 39.5.

How much was read: method section (feature extraction and matching). Not read: experiments of the CAVIS paper itself.
