# Track-On

Source: arXiv 2501.18487

What it does

Frame-by-frame tracker with memory.

Details, copied from the old README

- Track-On (arXiv 2501.18487, Table 1), frame-by-frame with memory, Kubric only: DAVIS AJ 65.0 / delta 78.0 vs CoTracker3 offline 63.3 / 76.2; RGB-Stacking 71.4 / 85.2 vs 74.0 / 84.9; Kinetics 53.9 / 67.3 vs 53.5 / 66.5. Quote: it "exceeds the performance of offline models that process the entire video at once" on DAVIS; offline models have "a clear advantage" of access to any frame. Windowed models "struggle with long video sequences due to restricted temporal coverage". Failure: thin surfaces, fast motion, scene cuts. Same architecture online vs offline in 3D: none found.

For our design

Online can match offline in 2D; no 3D same-architecture test found.

How much was read

HTML Table 1 (5 Dec 2026).
