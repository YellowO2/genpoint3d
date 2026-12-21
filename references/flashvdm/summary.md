# FlashVDM (2503.16302, ICCV 2025)

Speeds up vecset latent diffusion (Hunyuan3D-2, TripoSG, Step1X-3D, Michelangelo, CraftsMan) in two places: the VAE decoder (Adaptive KV Selection, Hierarchical Volume Decoding, an efficient decoder) and the DiT (Progressive Flow Distillation, 5 steps for turbo). Claims 45x faster VAE reconstruction and 32x faster generation; the GitHub page says under 1 s on a 4090.

Hunyuan3D-2 table: time 34.85 s to 1.04 s, ULIP-I 0.1303 to 0.1260, Uni3D-I 0.3151 to 0.3095. Others: Trellis 7.33 s / 0.3116; SF3D 0.21 s / 0.2676; SPAR3D 1.30 s / 0.2679; TripoSR 0.96 s / 0.1425.
VAE: 1024 grid 16.43 s to 0.382 s (V-IoU 93.6 to 91.9); 3072 grid 22.33 s to 0.491 s (96.11 to 95.55).

Hunyuan3D-2mini: 0.6B DiT, base / fast / turbo variants, about 6 GB VRAM for shape. Tencent Hunyuan Community licence.
