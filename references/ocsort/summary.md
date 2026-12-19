# OC-SORT (2203.14360)

SORT with observation-centric fixes: ORU re-updates the KF along a virtual path when a lost track is re-found, OCM adds a direction-consistency cost, OCR re-matches the last observation of unmatched tracks.

- Where to look: whole-frame detections, KF prediction used in the cost (Sec 3).
- Fast jump: ORU removes the noise built while the track was lost. Ablation Table ablation (ORU, OCM, OCR) and Table dancetrack: DanceTrack test 55.1 HOTA against ByteTrack 47.3. OCM Delta t = 3, lambda = 0.2 (Table ablation_OCM).
- Re-found: ORU and OCR re-associate by IoU on the last seen box, thresholds IoU 0.3, detection 0.4 and 0.6.

Read: method, ablations, settings. Older method, scope cut.
