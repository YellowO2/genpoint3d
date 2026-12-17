# Hunyuan3D 2.0 vs 2.1 shape stage (2501.12202, 2506.15442)

Read 18 Dec 2026: TeX of 2.0 (source/sections/method/geometry.tex) and 2.1 (doc/Train.tex), and the HF configs (tencent/Hunyuan3D-2 hunyuan3d-dit-v2-0/config.yaml, tencent/Hunyuan3D-2.1 hunyuan3d-dit-v2-1/config.yaml).

## ShapeVAE: the same in both

- In: surface points with normals, uniform plus importance sampled. 2.1: "We use 3D coordinates and the normal vectors from point clouds sampled from the surfaces" (Train.tex 29). 2.0: "an importance sampling method that samples more points on the edges and corners of the mesh" (geometry.tex 15).
- Queries are not learned: FPS of the input points. 2.1: "applying Farthest Point Sampling (FPS) separately to $P_u$ and $P_i$ to generate query points" (Train.tex 37); "processed through cross-attention and self-attention layers" (Train.tex 37).
- Decoder: "a projection layer maps the $d_0$-dimensional latent embedding to the transformer's hidden dimension $d$. Subsequent self-attention layers refine these embeddings, followed by a point perceiver module that queries a 3D grid", to SDF, "converted to a triangle mesh via marching cubes" (Train.tex 39).
- Token count: paper "a maximum sequence length of 3072" (Train.tex 46, same in 2.0). Released configs: 2.0 num_latents 3072, 2.1 num_latents 4096; embed_dim 64, width 1024, 16 decoder layers in both.

## DiT: different

- 2.0: FLUX style. "we adopt a dual- and single-stream network structure" (geometry.tex 52); image tokens and latent tokens share one attention (dual stream: separate QKV, joint attention; single stream: concatenated). Config: hidden 1024, depth 16 dual plus 32 single blocks, DINOv2 Giant ("dino giant", hidden 1536), 518 px. No positional embedding on latents.
- 2.1: U-ViT style with cross-attention and MoE. "We stack the 21 Transformer layers ... we leverage the dimension concatenation to introduce the skip connection of the latent code ... we employ the cross-attention layer to project the image condition into the latent code. In addition, an MOE layer is used" (Train.tex 55). Config: HunYuanDiTPlain, hidden 2048, depth 21, num_moe_layers 6, num_experts 8, top_k 2, use_pos_emb false. Paper says "DINOv2 Giant ... $518 \times 518$" (Train.tex 53), but the released config is "DinoImageEncoder # dino large" (hidden 1024, 518 px).
