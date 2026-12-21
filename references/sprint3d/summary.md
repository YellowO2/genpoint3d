# Sprint3D (2611.16701, AlayaLab)

Speeds up Pixal3D (TRELLIS.2-based, image to textured mesh) from a median 133 s to 4.05 s (33x) on one H200, still a full textured GLB.

Where the time goes: the four flows were 14% of 133 s, mesh post-processing 85% (UV unwrapping alone 94 s). So most of the gain is engineering (GPU post-processing), the rest is distillation: flows cut from 76 to 8 network evaluations (structure 4 steps by trajectory distillation, coarse and fine shape 1 step each by consistency, texture 2 steps).

Stage times: structure 0.35 s, coarse shape 0.19, fine shape 0.71, texture 1.39, remesh 0.45, bake 0.74, export 0.28.

Toys4K test (2,653 objects), input-view metrics, not chamfer: Pixal3D IoU 96.97, normal error 14.25 deg, 133.0 s; Sprint3D IoU 96.78, 13.00 deg, 4.05 s; TRELLIS.2 IoU 79.55; TripoSG 59.87; Hunyuan3D-2.1 59.82. Chamfer is not measurably different from Pixal3D (paired CI includes zero).

Code and weights out. Param count not stated.
