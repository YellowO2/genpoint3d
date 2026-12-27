# SimpleProc (Princeton, 2604.04925)

Made-up scenes only, to train many-view depth (MVSAnywhere), tested on real pictures (KITTI, ScanNet, ETH3D, DTU, Tanks and Temples). Up to 8 large lofted NURBS shapes, 160 to 320 small ones, half scattered and half clustered, tiny ones on the ground, a room box in half; bumps, noise and brick textures, boolean cuts; up to 80 lights; 8 cameras of 31 to 97 degrees.

Same size, 8,000 pictures (tab:same_budget, mean tau): theirs 77.13, eight curated sets 73.20, MegaSynth 71.13. Full size (tab:unlimited): 352,000 made-up pictures 79.99 against 81.80 for 692,000 curated; without ScanNet 86.62 against 86.25.

What mattered (appendix, 1,000 scenes, mean tau):
- shapes: only cubes, balls and cylinders 71.81, mixed with NURBS 75.18, NURBS only 76.77
- one large object 70.64, two 72.69, eight 75.88
- one colour 73.84, noise texture 75.51
- bumps off 75.18, on 76.40
- room box off 74.10, on 75.48
- one fixed field of view 69.37 to 74.10, random 75.88

ScanNet, where the answer needs knowing rooms and not matching views, is the one where made-up data loses.

Cost: 490 s of one CPU core to make a scene, 262 s a picture on a 3090. Code: github.com/princeton-vl/SimpleProc, BSD-3, Infinigen and Blender 4.5.

Read: whole paper and README, no code.
