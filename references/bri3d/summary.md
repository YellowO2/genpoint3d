# Bri3D (2611.07961, Nov 2026)

One image plus instance masks to a scene of separate whole objects. A trained scaffold network handles all objects jointly (coarse shapes and layout), then a refiner sharpens each object with a frozen TRELLIS. Objects only, no floor or walls. No code found.

Numbers: best on 3D-FRONT, tab:scene_metrics (CD x100): CD-S 0.87, CD-O 1.72, F-S 96.12, F-O 95.33, box IoU 0.754, against SAM 3D 2.11 / 0.627 and MIDI 2.14 / 0.624. Also tab:new_dataset_generalization and tab:ObjectCountIOUTime.

For us: the newest wide comparison table on MIDI's 3D-FRONT split; not usable without code.

Read: abstract and sec/4_experiments.tex tables.
