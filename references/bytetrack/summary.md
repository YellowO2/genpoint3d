# ByteTrack (2110.06864)

Tracking-by-detection: detector on the whole frame every frame, Kalman constant velocity predicts each track's box, used only for the IoU cost. BYTE matches high-score detections first, then low-score ones to the leftover tracks.

- Where to look: nowhere, no window. KF prediction only enters the cost (Sec 3, Algorithm 1).
- Fast jump: IoU cost only, reject IoU below 0.2. No fix for a jump past the box. Own gain: Table ass, SORT 74.6 to BYTE 76.6 MOTA, IDF1 76.9 to 79.3, IDs 291 to 159 (MOT17 val).
- Re-found object: lost track kept 30 frames; new track only for unmatched detections above tau 0.6.
- No DanceTrack number of its own; 47.3 HOTA on DanceTrack test in the OC-SORT paper.

Read: method, Algorithm 1, ablation tables, settings. Older method, scope cut by the user.
