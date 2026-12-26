# Δynamics

Source: arXiv 2605.20576 (CVPR 2026), TeX in source/. Read: method, main tables. No code link found.

A 3B vision-language model reads 10 frames and writes a MuJoCo scene file: spheres, cylinders and boxes with size, pose, mass, friction, speed, and the camera.

- 97% of made scenes get the right set of objects (with optical flow as input). Up to 6 objects, on a table.
- Real videos (its real-world table), mask IoU first frame / whole clip: 0.57 / 0.26 as it comes, 0.72 / 0.41 best of 32 with motion reasoning, 0.57 / 0.65 after fitting the numbers.
- Score: play the scene, compare masks (IoU) and flow (EPE), plus the error of each number.

For us: the only one here that goes from video to a playable list of simple shapes in one pass. Table tops, not streets; one pass alone drifts over the clip.

Code: none as of 26 Dec 2026 (project page iandrover.github.io/2026_dynamics links only arXiv; nothing on GitHub).
