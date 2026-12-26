# KITTI-360

Source: arXiv 2109.13410, TeX in source/. Read: annotation parts.

Real suburbs, 73.7 km, over 300K pictures and 80K laser scans. Every still and moving thing is marked in 3D by hand as boxes and ellipsoids, the ground as stretched polygons; 37 classes, among them pole, small pole, traffic light, sign and lamp. One id over the whole drive. An instance class gets one box, others several. Free after registration, CC BY-NC-SA 3.0.

PrITTI (2506.19117, source in pritti/) trains a DETR-style decoder on these: a fixed number of slots per class, Hungarian matching inside each class, losses on existence, centre and a size-and-turn matrix. It makes streets up; it does not read them from video.

For us: the only real streets found with shapes as the truth. A pole is a box around it, not its round surface.
