# SEA-RAFT (2024), only the correlation code read

core/corr.py CorrBlock (read 15 Dec 2026): the all-pairs correlation of the two feature maps is computed once per image pair (fmap1^T fmap2 / sqrt(dim)), the second map halved per level; each iteration then only samples a (2r+1)^2 window of this scalar volume per pixel and level. An optional alt_cuda_corr (imported at l.7, from RAFT) computes the dot products on demand instead, for memory.
