SimpleTrack (2111.09621): four parts (preprocess, motion, association, life cycle) on Waymo and nuScenes.
- Where: detector over whole scene; Kalman CV prediction.
- Jump: 3D GIoU as cost; at 2 Hz nuScenes a CV motion model using the detector velocity is no worse than a Kalman filter (0.690 vs 0.687 AMOTA); KF is better at 10 Hz Waymo.
- Re-found: two-stage association with low-score detections, and outputting motion-model predictions at low score for lost tracks: IDS 754 to 519, +2.0 AMOTA. About 91 to 95 percent of ID switches on Waymo come from early termination, not wrong matching.
Read: pipeline, setup, ablation, rethink, supplement parts.
