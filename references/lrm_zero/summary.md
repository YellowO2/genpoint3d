# LRM-Zero and Zeroverse (NeurIPS 2024)

Trains a picture-to-Gaussians model on made-up single objects only. An object is 1 to 9 primitives (5 kinds: cube, sphere, cylinder, cone, torus) freely scaled, turned and put together, overlaps not handled, a random texture on each surface, then height fields, boolean cuts or wireframes (40% height field only, 40% cut, 20% wireframe). 400K objects, 32 views each, uniform light, true cameras, 64 A100 for 3 days.

Against the same model on Objaverse, 8 views, 512 (tab_best): GSO 31.62 against 33.23 dB, ABO 28.71 against 30.92. On real scans OmniObject3D 25.81 against 29.32, on real OpenIllumination pictures 14.44 against 14.02 (tab_generalization).

What mattered (GSO, 256): all 30.78, without height fields 29.22 against 30.24 in its own pair, without cuts 29.82, without wireframes 30.75. More cuts (60 to 80%) made training fail. 20 times the data added nothing at equal steps (31.08 against 31.47 for 400K) and larger models were worse.

The authors blame the missing meaning of things for worse guesses of unseen parts.

Code: github.com/desaixie/zeroverse, single objects, bpy 3.6, saves each primitive's kind, size, place, turn and height field.

Read: method, tables, ablations, supplement, the generator's code in part.
