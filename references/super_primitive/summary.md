# SuperPrimitive: one piece, one shape from its normals, one unknown scale

2312.05889, CVPR 2024. Read 26 Dec 2026 from TeX: method, ablation, tables. Code out (github.com/makezur/super_primitive, own licence; its script fetches SAM and normal weights).

SAM cuts the picture into the smallest pieces; inside each, predicted normals are summed up into a shape of any curve, up to one scale. The scales and the camera are then solved over several frames by matching colours.

| TUM camera error, m (ablation) | |
| --- | --- |
| each piece at one depth | 0.257 |
| each piece flat but tilted | 0.208 |
| each piece curved by its normals | 0.153 |

Assumes the surface is unbroken inside a piece; they say a network that cuts pictures exactly that way "does not exist", so they use SAM. Rooms only. No number on thin things.

For us: another case where curved pieces beat flat ones, by camera error, not depth. The shape is not a few numbers.
