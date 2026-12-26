# SceneScript (and Fast SceneScript)

Source: arXiv 2403.13064 (ECCV 2024) and 2512.05597, TeX in source/ here and in fast_scenescript/. Read: method, metrics, layout tables, the extensions section, code README. Not the code.

A room written as commands (make_wall, make_door, make_window, make_bbox), one token at a time, from the laser-like points of the glasses, or from pictures.

- F1 at 5 cm on their made rooms, mean / wall / door / window: points plus pictures 0.903 / 0.943 / 0.959 / 0.806, pictures only 0.661 / 0.687 / 0.798 / 0.497.
- make_prim, boxes and stretched cylinders for tables, chairs and sofas: pictures only shown, no numbers. Truth came from running a primitive fitter on the ABO CAD models.
- Score: same-class shapes paired by Hungarian matching on entity distance, the largest corner distance; then F1 at a distance, and the average F1 over 1 to 100 cm. Boxes: F1 at IoU 0.25 and 0.5. F1 and not AP, because a language model gives no comparable confidence.
- Released: inference only, points in, two weights, CC BY-NC. The picture version is not out.
- Fast SceneScript: about 5 times faster decoding (5.09 and 5.14) at the same accuracy.

For us: the scoring recipe, and the closest thing to a scene as a shape list. Rooms only.
