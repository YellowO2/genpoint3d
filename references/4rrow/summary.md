# 4RROW

Source: arXiv 2612.01686 (1 Dec 2026), the ARROW and D4RT line. No code link found.

What it does

One feed-forward model for 4D reconstruction, 3D point tracking and video instance segmentation. DINOv3 is made a video model (TimeDINO: global attention over all frames, temporal RoPE). K = 64 learned instance queries are put into the backbone as extra tokens in its last 4 layers (EoMT), then mean-pooled over frames. Point queries (pixel, source time, target time, camera time) are decoded for 3D position and, by a dot product with the instance queries, for which instance they belong to.

Key numbers

- TAPVid-3D: AJ 0.225 against D4RT 0.212 (4_results_vis.tex, text; split and length as D4RT's, so likely the first 48 frames).
- Ablation: TimeDINO needed for instance segmentation; VideoMAEv2 with distilled frozen DINOv3 58.6 (tables/ablation_timedino_vis.tex).

How the queries are trained

- Hungarian matching of queries to true instances on mask and class, as Mask2Former; point-level focal and dice loss (3_method.tex, eq. inst).
- Queries are "the same for each frame", "temporal but not spatial RoPE" (sec. 4D Object Instance Tokens).

For our design

- The nearest published form of our slots: object queries over DINOv3 that each point picks. Differences: the queries sit inside the backbone layers (fine-tuned), not reading frozen patches from outside; they carry identity only, no pose; the loss is on point masks, not on motion.
- Suggests a test: give our slots a membership loss on true masks (Hungarian, focal plus dice) before asking them for a pose.

Read: method, results on VIS, ablation list. Not read: Waymo and ScanNet results, supplement.
