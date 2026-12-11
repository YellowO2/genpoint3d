# TTT3R, BAT3R and VGGT-Long

Source: TTT3R arXiv 2509.26645, BAT3R arXiv 2610.16330, VGGT-Long arXiv 2507.16443

What it does

Long-sequence feed-forward reconstruction and its chunked classical back end.

Details, copied from the old README

- TTT3R (arXiv 2509.26645, text only; tables are figures): "2x improvement in global pose estimation over baselines" (CUT3R), 20 FPS, 6 GB; VGGT and StreamVGGT out of memory after about 150 frames on a 48 GB GPU; CUT3R "drifts on long sequences". BAT3R (arXiv 2610.16330) and HIST3R say the best online method does not yet match VGGT. VGGT-Long (arXiv 2507.16443, ICRA 2026, abstract only): chunks, overlap alignment, loop closure, kilometre scale, no retraining. A 2026 trend from search: feed-forward front end plus a classical back end (ARTDECO, M3, arXiv 2603.16844).

For our design

A 2026 trend: feed-forward front end plus a classical back end.

How much was read

TTT3R text only, tables are figures; VGGT-Long abstract only (5 Dec 2026).
