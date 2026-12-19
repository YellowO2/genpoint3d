# Ultralytics built-in tracking (github.com/ultralytics/ultralytics, ultralytics/cfg/trackers/)

Read from the main branch YAMLs, 20 Dec 2026. Detector on the whole frame every frame, then BYTE-style two-stage matching.

bytetrack.yaml: track_high_thresh 0.25, track_low_thresh 0.1, new_track_thresh 0.25, track_buffer 30, match_thresh 0.8, fuse_score True.

botsort.yaml (default): the same plus gmc_method sparseOptFlow, proximity_thresh 0.5, appearance_thresh 0.8, with_reid False, model auto.

So by default: no search window, KF constant velocity for the cost, IoU cost (score fused), no box expansion, lost tracks kept 30 frames, camera compensation only in botsort. A fast jump past the box means no match; the detection starts a new track at 0.25.

Not read: the Python tracker code (bot_sort.py), nor which YOLO release is newest.
