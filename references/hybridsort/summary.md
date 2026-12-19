# Hybrid-SORT (2308.00783)

Adds weak cues to SORT: confidence state (TCM), height IoU and direction. Table component_ablation: DanceTrack val 53.1 to 63.0 HOTA across the components. Table DanceTrack: test 62.2 HOTA, 63.0 with ReID (65.7 in TrackTrack's table with SBS50 features).

- Where to look: whole frame, KF prediction in the cost.
- Fast jump: height-modulated IoU (HMIoU) and direction cost, no expansion of the box.
- Re-found: cost mixes HMIoU, cosine, confidence and angle; track buffer as ByteTrack.

Read: method, ablation, DanceTrack table. Older method, scope cut.
