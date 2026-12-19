Fusion-Poly (2603.08199, 2026): Poly-MOT line with 4 Hz async camera detections between 2 Hz LiDAR frames. Test AMOTA 76.5 (table nu_test), IDS 282; MCTrack 76.3, DINO-MOT 76.3, Fast-Poly 75.8.
- Where: detector over whole scene; Kalman prediction at every async step (high-frequency prediction), so the gap per step is halved.
- Jump: A-gIoU cost with per-class thresholds; 3-phase cascade: mixed (LiDAR+camera) detections, then pure 3D detections, then pure 2D detections matched by projecting the track to the image with 2D IoU (Section on FACM).
- Re-found: confidence-calibrated life cycle (FATE) plus the 2D phase keeps tracks alive.
- Ablation (table ablation, val): cascade matching 75.5 to 76.6 AMOTA, IDS 884 to 470; FATE +0.2 (sync), +0.4 (async); async 4 Hz data +0.1 alone, 77.1 full; table asso: cascade +1.6, 2D assist +0.6.
Read: abstract, association, tables, ablation text.
