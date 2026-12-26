# I2CD (2610.03453)

A trained network: one picture in, up to 12 solid convex pieces out, loads in MuJoCo as is, 0.51 s. Frozen Hunyuan3D-2-mini with a 38M head. The paper says code and models will be released (Sec. 1); not out on 26 Dec 2026.

- Loss: inside or outside at points (half near the surface, half anywhere), the two classes balanced, without which it falls to empty; plus 0.1 contrastive on pairs of points that can or cannot share a piece.
- Solid: a piece is a set of 12 planes, so it cannot be hollow. No exist output: pieces that are nowhere inside are dropped, 11.94 of 12 stay.
- Start: tiny weights, planes spread over the sphere, centred.
- Data: 121,056 meshes, about 9 GPU-hours, lr 3e-4.
- IoU 65.7% on OmniObject3D and GSO, against 62.8 for Hunyuan3D then CoACD.

For us: closest to picture in, engine shapes out; one object, one picture, convex pieces not simple shapes.
Read: method, training, tables. Nothing was run.
