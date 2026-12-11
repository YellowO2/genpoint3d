# DELTA

Source: arXiv 2410.24211, ICLR 2025, code snap-research/DELTA_densetrack3d

What it does

Dense 3D point tracker. The baseline the newest papers compare against most. Source of the Kubric3D numbers.

Details, copied from the old README

| DELTA | arXiv 2410.24211, ICLR 2025 | `snap-research/DELTA_densetrack3d` | The baseline the newest papers compare against most. Source of the Kubric3D numbers. |

DELTA (`delta/repo`)
- Kubric3D, 143 test videos of 24 frames, a query on every pixel: AJ 81.4, APD3D 88.6. Dense queries, so not like-for-like with sparse ones.
- Predicts depth as `log(d_t / d_1)`.

Kubric3D is the right comparison: same simulator, 24 frames, RGB-D with true depth (DELTA, Table 3). APD3D is our APD.

| method | AJ | APD3D | OA |
| --- | --- | --- | --- |
| DELTA | 81.4 | 88.6 | 96.6 |
| DOT-3D | 72.3 | 77.5 | 88.7 |
| SpatialTracker | 42.7 | 51.6 | 96.5 |

DELTA trains on 5,632 Kubric videos; we have 3,144 train clips.

For our design

Kubric3D is the right comparison for our synthetic test. DELTA trains on more Kubric videos than we have.

How much was read

Code read: delta/repo. Table 3 numbers as quoted. Date of reading not recorded in the old README.
