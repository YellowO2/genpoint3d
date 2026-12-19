MeMoSORT (arXiv 2508.09796, AAAI 2026). Online SORT-style tracker with a learned filter and hand-built association: a Kalman filter whose prediction and update are corrected by LSTM memory plus MLPs (MeKF), and a motion-adaptive IoU (Mo-IoU) on top of Deep OC-SORT's pipeline. DanceTrack test HOTA 67.9, AssA 54.3, DetA 85.0 (Table result-dance); SportsMOT test 82.1 HOTA, AssA 75.6 (per ARC-SORT's table). Not a learned associator: the cost is still IoU.

What is learned, input
- MeKF: a Memory Update Gate (LSTM over past states) feeds a State Prediction Gate and State Update Gate (MLPs) that output compensation terms to the Kalman prediction, measurement and covariance, so a failed network leaves the plain Kalman as fallback (Sec Memory-Assisted Kalman Filter). Input: box history. Trained with AdamW lr 1e-4; parameter count, GPUs and time not stated. Detector YOLOX fine-tuned on CrowdHuman plus the target dataset (extra data).
- Mo-IoU: expanded IoU times height IoU; expansion and height weights switched by the track's speed (fast: bigger expansion), thresholds from percentiles of training velocities (Implementation details).

Far-from-prediction
- Learned prediction brings the predicted box closer; the rest is a hand rule: box expansion grows for fast tracks, height IoU keeps occluded neighbours apart. Appearance (ReID) only adds 0.4 HOTA on val. No hard gate.

Cost
- FPS on DanceTrack val: plain 74.5, with MeKF 60.8, with Mo-IoU 49.4, with ReID 28.8 (Table abl-component). Online.

Against a hand rule (val, tables abl-component, abl-motion, abl-IoU)
- Motion model: none 55.24, Kalman 56.94, LSTM 60.16, Transformer 64.12, Diffusion 65.91, MeKF 67.41 HOTA (AssA 49.6).
- IoU variant on MeKF: IoU 67.41, EIoU 70.80, HM-IoU 72.70, HA-EIoU 75.21, Mo-IoU 77.54; ReID 77.91. So learned motion gives 10 HOTA over Kalman, the hand-built metric another 10.
- The val numbers are far above test (77.9 vs 67.9 test).

For our design
- Shows a learned residual on a Kalman prediction (fallback if the network fails) gives a lot with little code, but the hand expansion rule still does the far-jump handling. Test gain over Deep OC-SORT 61.3 is 6.6 HOTA.

Read: Methodology, implementation details, benchmark and ablation tables from aaai2026.tex. Code not checked.
