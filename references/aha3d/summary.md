# AHa-3D

Source: arXiv 2612.15487, TeX in source/. Code: github.com/KevinXu02/aha-3d.

A coding agent rebuilds a photo or video as a Blender scene. Pi3X cameras and points, SAM 3 masks. Room shell: a RANSAC plane per wall, floor and ceiling, joined at the corners. Blender only, no physics engine.

How the agent is shown what is off (table xray, sec 4 X-Ray). A known error is put into one thing of a HARMONY300 photo. Name its kind and direction, 100 cases: photo and render side by side 84%, plus the build's edges drawn on the photo 86%, plus the depth difference 89%, plus both 94%, plus the pose solver's fit 98%. Repair, share under 1 cm: with the depth difference 30%, edges added 45%, solver added 63%. When the shape is wrong too, 3.75, 3.81 and 3.63 cm: edges do not help. Whole scenes (table supp_ablflow, 50 scenes): distance .0390, solver .0370, both views added .0349.
Quote, method: an error shows as an offset "even when it is only a few pixels".
Limits: a big language agent, not a taught small network; no split by place, turn and depth; edges were never tested in repair without the depth difference. Reference depth is noisy, so edges are the second check.
Read for this: method, feedback and refinement ablations, supplement on whole scenes.
