# Compact-SDF (2511.14539, AAAI 2026)

One list of 256 per shape, fitted with the network (no encoder), read by two networks as a true signed distance, no cut. Code eoozbq/Compact-SDF, Apache 2.0; thin: the training script is for one Stanford shape.

Global reader, from the code:
- in: list, xyz, sin and cos of xyz times 1, 2, 4 to 128 (no pi)
- 8 hidden layers of 512, ReLU, the whole input joined again at the middle; no weight norm, no tanh, no dropout
- start as a sphere: hidden weights std sqrt(2/512), bias 0; last layer weights 2 sqrt(pi)/sqrt(512), std 1e-6, bias -.5
- list start std 1/sqrt(256), norm at most 1

Local reader: the same, with 128 numbers from a 129^3 grid shared by all shapes in place of the waves.

Spots, from the code: shape within [-.9, .9]. Global: 360,000 surface points moved by noise std .025, plus 180,000 anywhere in the cube. Local: every point of a 512^3 grid within 6 cells of the surface (paper says 3), plus a 128^3 grid. Each step half within .1 of the surface, a quarter outside, a quarter inside.

Training, from the code: plain L1 (paper writes squared), Adam, networks and lists 1e-3, grid .1, halved every 1,000 epochs; list pull 1e-4 times the norm, growing over the first 100 epochs; chairs 50,000 spots a shape, 15 shapes a step. Epochs: 40,000 in the code, 4,000 in the paper. One A40 48 GB, no time given.

Scores: ShapeNet CD .607, DeepSDF 7.03. On 100 chairs both readers 4.05, global only 4.29, grid only 14.6 (this figure's unit does not agree with the other tables, .40). Bands in that figure: 4.05 with the default, 11.6 with a wide one. List 8, 16, 32, 64, 128: .443, .433, .410, .397, .409. Waves are not tested by themselves.

Read: TeX tables and code.
