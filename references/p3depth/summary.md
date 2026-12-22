# P3Depth and others who predict depth through a plane or an object

Read 23 Dec 2026. P3Depth (CVPR 2022, 2204.02091): method, results, ablation, conclusion, part of the supplement, from TeX. The others only where they answer: does depth get better than plain per-pixel depth?

## P3Depth

Every pixel predicts its plane's coefficients, an offset to a seed pixel on the same plane, and a confidence. It takes the seed's coefficients, reads depth from them at its own pixel, and blends that with its own depth by the confidence. No clustering and no averaging: each pixel borrows from one other pixel. Both its own depth and the final depth are supervised.

NYU, ResNet101, ablation table (tab:ablation):

| setting | A.Rel | RMSE | delta1 |
| --- | --- | --- | --- |
| direct depth | 0.142 | 0.458 | 0.821 |
| plane coefficients, no sharing | 0.144 | 0.487 | 0.811 |
| direct depth with offsets | 0.140 | 0.453 | 0.824 |
| coefficients with offsets | 0.116 | 0.390 | 0.877 |
| and offsets chained | 0.113 | 0.378 | 0.884 |
| coefficients with only the mean plane loss | 0.118 | 0.395 | 0.872 |
| everything | 0.104 | 0.356 | 0.898 |

The representation alone wins nothing; sharing it wins 18% of A.Rel; a loss on local surface shape alone wins nearly as much.

What went wrong:
- Far things: "as the depth of the scene increases, the projections of distant parts ... get smaller. This causes difficulties in predicting offset". KITTI server SILog 12.82 against BTS 11.67; best up to 50 m, not at 80 m.
- The offsets have no truth of their own and could collapse to zero.
- Where a surface is not a plane the shared value is wrong, hence the confidence.
- Another dataset without training: worse than VNL on DIODE (0.373 against 0.291) and ETH3D (0.343 against 0.331).

## The others

- DID-M3D (ECCV 2022, 2207.08531): each of 7 x 7 cells on a car predicts its surface depth plus its offset to the car's 3D centre, averaged by confidence. KITTI val moderate AP3D 11.24 to 13.24 by the split alone, 16.12 with uncertainty, confidence and averaging (tab main_abala). It scores the object's centre, not a depth map, and the offset is not divided by the size.
- InstanceDepth (ICCV 2025, code ViktorLiang/GID): Depth Anything V2 with depth ranges, then a second stage that corrects depth per object from masks, shape priors and which object is in front. Its own GID set, REL 0.0524 to 0.0506 to 0.045, RMS 0.436 to 0.419 to 0.397 (Table 4). On NYU, where only the first stage is trained, no gain: 0.056 as Depth Anything V2 (Table 3). Not centre plus offset. Read: abstract, Tables 2 to 6 and their text.
- PlaneRCNN (1812.04072): NYU Rel 0.124 against PlaneNet 0.129, no comparison with plain per-pixel depth. PlaneTR (2107.13108): Rel 0.195, worse than PlaneRCNN's 0.183 (tab:nyu_depth); predicting plane centres beside it helps finding planes.
- RoSAMDepth (2610.38587): self-supervised driving depth, SAM masks only in training. Forcing depth to be consistent inside each mask made it worse (tab:sasc), because SAM's fragments put breaks inside one object.

## For our design

Nobody we found predicts middle plus where times size, averages the middle and size over an object's voting pixels, and scores the depth against plain per-pixel depth. The nearest evidence says the gain comes from the sharing, that each pixel keeps its own depth as a way out, and that small far things are where the votes fail.
