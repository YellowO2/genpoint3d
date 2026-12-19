# Deep-EIoU (2306.13074)

Expansion IoU, iterative: scale the boxes up in steps (E 0.7 start, step 0.1, 2 iterations) until matched, fused with appearance by min of cost. SportsMOT leader of its time (test 77.2 HOTA, Table sportsmot).

- Where to look: whole frame, KF prediction for the cost.
- Fast jump: EIoU, ablation in Table add. Unmatched stage E 0.5, low-score E 0.7.
- Re-found: track buffer 60, thresholds 0.25 and 0.5, linear interpolation after tracking.

Read: method, tables, settings.
