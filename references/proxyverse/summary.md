# ProxyVerse-15K (2611.36315)

Video of driving, walking and homes to a list of typed, oriented boxes with a pose per frame, people as jointed templates. 14,923 clips, 112 h, labelled by an agent with perception models; a one-pass baseline is trained on it.

How the baseline works (experiments, supplement): 8 frames with camera poses, frozen Pi3X, four heads (25.9M). Heatmap peaks give centres of 27 classes with a 3D box; the peaks become track queries (centre, heading, visibility over 8 frames); the ground and a bird's-eye map of buildings, walls and fences are separate heads. Fixed rules and templates assemble it. Taught by copying the automatic labels.

Numbers (Table v2p, against hand-checked labels):
- driving object F1 0.469, DetAny3D 0.353
- walking: vehicle F1 0.404 against 0.220, person 0.609 against 0.308; building bird's-eye IoU 0.154, wall 0.056; track F1 0.359, 9368 ID switches
- unseen homes: wall F1 0.682, SpatialLM 0.383
- the automatic labels themselves, walking: person F1 0.815, vehicle 0.478, building IoU 0.165 (tab distill_full)

For us: the nearest in input and output (street video to a playable scene with motion). It is objects with class names, one box each, not shapes; no test on unseen classes. Its street buildings and walls are poor even in the labels, so they are not a teacher for those.

Read: pipeline, dataset, experiments, supplement. No code read.
