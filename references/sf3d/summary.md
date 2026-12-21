# SF3D (2408.00653) and SPAR3D (2501.04689), Stability AI

SF3D: feed-forward LRM (triplane to mesh), UV-unwrapped low-poly mesh, 0.5 s on H100. About 1.0B parameters (HF safetensors). Licence: Stability AI community (gated).

SF3D paper table (GSO), CD / FS@0.1 / FS@0.2 / FS@0.5 / s:
TripoSR 0.111 / 0.645 / 0.869 / 0.980 / 0.3; SF3D 0.098 / 0.701 / 0.894 / 0.988 / 0.5; InstantMesh 0.138 / 0.549 / 0.801 / 0.967 / 32.4; LGM 0.195 / 0.376 / 0.654 / 0.928 / 64.6; CRM 0.179 / 10.2 s; OpenLRM 0.160 / 2.0 s; ZeroShape 0.160 / 0.9 s. OmniObject: SF3D CD 0.090.

SPAR3D: a 16-block point diffusion (width 1024) first guesses a point cloud, then a triplane transformer (DINOv2-L, 3072 tokens) and DMTet meshes it, which gives better hidden sides. 0.7 s. About 2.0B parameters (HF). Same licence. About 10.5 GB VRAM.
SPAR3D paper table (GSO, different protocol), CD / FS@0.1 / FS@0.2 / s:
SPAR3D 0.120 / 0.584 / 0.850 / 0.7; SF3D 0.137 / 0.540 / 0.806 / 0.3; TripoSR 0.145 / 0.501 / 0.784 / 0.2; InstantMesh 0.135 / 0.545 / 0.812 / 36.1; LGM 0.196 / 41.0 s.

Speed source: regression, no iterative denoising over the shape.
