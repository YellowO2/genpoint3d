# TrackTrack (CVPR 2025, no arXiv; repo kamkyu94/TrackTrack)

Tracking-by-detection with YOLOX-X, NSA Kalman, CMC, FastReID SBS50. Two ideas: Track-Perspective Association (TPA) and Track-Aware Initialization (TAI).

- Where to look: whole frame, no window. KF predicts the box for the cost only (Sec 3.3).
- Fast jump: no expansion. Cost is HMIoU, cosine, confidence and angle as in Hybrid-SORT (Sec 3.1). TPA matches each track to its best detection, taking mutual row and column minima, removing them, repeating (Fig 3) over high, low and "deleted" detections (high-score boxes that NMS 0.8 removed, recovered from NMS 0.95), with penalties tau_p and tau_q. Repo: cost 0.5 IoU distance + 0.5 cosine, iou_sim below 0.10 set to 1.
- Re-found object: lost tracks stay in the matching with the tracked ones (max_time_lost in repo run args); new tracks (3 frames or younger) matched separately. TAI starts a new track only for a detection that does not overlap a matched track's last box or a more confident detection (NMS with matched boxes as anchors, Fig 4).
- Numbers: Table 3 DanceTrack test 66.5 HOTA (ARC-SORT quotes it; the table got cut in the pdf text, not read in full), MOT17 test 67.1, MOT20 test 65.7. Table 4 ablation HOTA: baseline 67.3 / DanceTrack val 61.9; TPA 68.5 / 62.9; TAI 67.4 / 62.6; both 69.1 / 63.3. Table 5: Hungarian to TPA +1.0 HOTA, +2.2 AssA on MOT17 val, more on DanceTrack. Table 7: Ddel, 68.6 to 69.1.
- No SportsMOT in the paper.

Read: paper.txt method, experiments, ablations; repo tracker.py, utils.py parts. Not read: supp.txt, hyperparameter values of run.py.
