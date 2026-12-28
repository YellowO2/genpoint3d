# C4RT

Source: arXiv 2612.29812, "Complete 4D Reconstruction and Tracking, No Surface Left Behind" (Dec 2026). No code line found in the TeX.

What it does

A video of one moving thing (cropped by a mask in the 2D tracking test) to one set of 2048 vectors per frame, in that frame's camera axes, made by a denoiser on frozen MoGe notes. Two small decoders read it: for a pixel, how many surfaces its ray crosses and the depth and normal of each, hidden ones included; for any such point, where it goes between any two frames. The output is points along rays, not shapes. A version retrained on rooms takes one still picture.

Key numbers

- Shape over time, Chamfer x100: Objaverse-Anim 2.25 (next best 3.80), ActionBench 5.01 (5.94), Motion80 6.08 (6.52) (tables/video-reconstruction)
- Rooms from one picture, all surfaces: 3D-FRONT 6.8, SAGE-10k 5.3, SCRREAM 5.4, WorldTracing 13.7, 9.8, 10.2; best of eight tries (scene-reconstruction-all)
- Trained on about 690K still and 49K moving assets; 50 denoising steps, 16 frames

What it found

- The same encoder taught to answer in one go "averages the possible hidden surfaces into blurry, thick layers" and flying bits; the denoiser gives one sharp guess (supplement, regression figure)
- Where two surfaces touch, the motion of a point averages the two unless the point carries a mark of which surface it is on (supplement D, motion decoder)
- Real scans have holes and a model trained on them copies the holes, so they first train on made-up rooms, fill the scans with that model, then train on both (supplement B)

Limits, in its own words: "does not perform well on outdoor scenes"; the set grows with the frames; a guessed back can be wrong (a clown given a tail).

For us: the nearest on motion of a surface never seen. One thing in a video, no floor or walls moving with it, no separate shapes, camera-frame only (placing it in the world uses VGGT-Omega).

Read: TeX of the main text and supplement A in part, B, D in part, F. Not read: supplement C and E.
