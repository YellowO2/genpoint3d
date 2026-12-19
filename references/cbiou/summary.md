# C-BIoU, Hard to track objects with irregular motions (2211.14317)

Enlarges each box by a buffer before IoU so a fast jump that misses the box still scores, with a cascade of a small then a larger buffer.

- Where to look: whole frame; predicted box by an average-velocity model (not KF), only for the cost.
- Fast jump: BIoU o_b = (x-bw, y-bh, w+2bw, h+2bh); cascaded b1 < b2, best [0.3, 0.4] (Table ablation_on_oracle_detection). DanceTrack test 60.6 HOTA (Table mot17_dancetrack_test) against ByteTrack 47.3.
- Re-found: the larger buffer is the second stage on leftover tracks.

Read: method, ablation, test table. This is the root of the box-expansion idea.
