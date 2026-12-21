# Hunyuan3D-Omni (arXiv 2509.21245, Tencent, Sep 2025)

One image plus an optional control (partial point cloud, 16³ voxels, a box or a skeleton) to a whole mesh, built on Hunyuan3D 2.1.

- Base: Hunyuan3D 2.1 ShapeVAE (surface points to a vecset, SDF decoder, marching cubes) and its flow DiT (21 layers, width 2048, MoE); image by DINOv2-L.
- Control encoder: every control becomes points N×6, positional embedding plus a linear layer, plus a type embedding; these tokens are joined to the image tokens as the DiT's condition (method section).
- Training: DiT and control encoder at lr 1e-5; partial clouds are simulated from true points by random drops and noise.
- Numbers: none, qualitative only. The base is in others' tables: Hunyuan3D-2.0 SA-3DAO chamfer 0.0866, 2.1 0.1126 (SAM 3D, shape table).
- Weights out on HF tencent/Hunyuan3D-Omni, Tencent Hunyuan Community License; training code not out.

For us: the simplest standard way to give a 2D-to-3D generator our seen points is extra tokens beside the image tokens, trained with points made partial by dropping and jitter. No number says how much it helps.

Read: the whole main TeX (colm2024_conference.tex).
