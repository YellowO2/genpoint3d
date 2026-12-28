# UniPR

Source: arXiv 2603.19616 (CVPR 2026). TeX in source/.

What it does

Stereo pair in, all objects in one forward pass out: DINOv2 stereo features lifted to a triplane (UVD) by stereo cross-attention, then a DETR decoder with 150 object queries gives per query a confidence, 3D position, scale and a shape embedding that a pretrained VAE decodes. Rotation is not a head: it is inside the pose-aware shape (objects normalised in a unit sphere, rotated). Category comes from CLIP on the projected 2D box.

Key numbers

LVS6D (own dataset, category-level, 1000 test images), AP / APE / ACD:

| Method | Easy | Medium | Hard |
|---|---|---|---|
| Coders (stereo, query-based) | 0.102 / 2.200 / 2.348 | 0.112 / 2.144 / 3.084 | 0.070 / 2.230 / 10.146 |
| Coders with PASR | 0.495 / 1.332 / 0.850 | 0.572 / 1.522 / 1.225 | 0.483 / 1.711 / 1.816 |
| UniPR | 0.702 / 0.885 / 0.413 | 0.764 / 1.096 / 0.761 | 0.752 / 1.248 / 1.224 |

TOD (3D50 / 10deg 10cm): Coders 99.8 / 90.8, UniPR 97.5 / 86.9 (UniPR loses). SS3D (3D50 / 5deg 5cm): Coders 61.7 / 54.7, UniPR 89.3 / 78.4.
Shape against Trellis and Hunyuan2.1 given GT box, mask and pose: CD 0.0083 vs 0.1096 / 0.0644; 0.63 s per scene vs 43 s / 371 s for 5 objects.
No BOP, YCB-Video or per-object-crop pose method (FoundationPose, WAPR) is compared.

Quotes

- "a self-attention module to facilitate interactions among object queries" (3.3, decoder)
- "a cross-attention module to integrate stereo-aware image features" (3.3)
- "integrates information from the entire image" (4.2, against segmented-region methods)

What was read

Abstract, method (3), experiments (4) in full from the TeX. Not read: intro, related work, most of the supplement (only the shape loss read), code (none found).

The shape code (added 28 Dec 2026, sec 3.2, 4): writer and reader trained first, then frozen. Writer sees 2,048 surface points, one code of 64 numbers (mean and spread), graded on inside/outside and a pull to a Gaussian (weight not found). About 6,300 scans, each randomly turned, "approximately 76M training pairs". The picture side says mean and spread in one pass, graded on the code (KL to the writer's) and on the reader's inside/outside (supplement; corrected 28 Dec: without the KL AP .752 to .675, ACD 1.224 to 2.947), plus place and size. The turn is inside the code: as the camera sees it, AP easy/medium/hard .702/.764/.752, standard axes .370/.330/.196; ACD on hard 1.224 against 12.363. One picture instead of stereo: AP .173/.266/.270.
