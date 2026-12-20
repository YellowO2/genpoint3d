# ORD-WM

Source: arXiv 2610.23156, TeX in source/.

A transformer world model over object tokens from RGB-D point clouds. Fixed objects (support surfaces) are one SDF latent token each with a role embedding, beside floating-object and gripper tokens, and are never updated. Distances from each object to the gripper and to the nearest floating object are auxiliary targets. Ablations cover SE(3) updates and the latent, not the fixed objects.
