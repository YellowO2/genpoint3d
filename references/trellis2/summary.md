# TRELLIS.2 architecture (2512.14692, microsoft/TRELLIS.2)

Read 18 Dec 2026 from the TeX (main.tex) and the released configs (HF microsoft/TRELLIS.2-4B, pipeline.json and ckpts/*.json). Links: https://arxiv.org/abs/2512.14692, https://github.com/microsoft/TRELLIS.2, https://huggingface.co/microsoft/TRELLIS.2-4B

## Shape autoencoder (SC-VAE)

- In: O-Voxel, sparse active voxels on an N^3 grid (no SDF or other field). "O-Voxel represents it as a collection of feature tuples associated with \emph{sparse} voxels on a regular 3D grid" (line 157); "we \emph{do not utilize any field representation}" (line 185).
- Per voxel shape features (lines 198-202): "Dual vertex $\boldsymbol{v}_i \in \mathbb{R}_{[0,1]}^3$", "Edge intersection flags $\boldsymbol{\delta}_i \in \{0,1\}^3$", "Splitting weights $\gamma_i \in \mathbb{R}_{>0}$ ... following the flexible topology rule in~\cite{shen2023flexicubes}". Materials (PBR) are a second O-Voxel and a second SC-VAE (line 326).
- Encoder: "a \emph{fully sparse-convolutional network}", "Unlike transformer-based designs in priors work" (line 253); "our encoder hierarchically downsamples sparse voxel features through multiple residual blocks, and the decoder mirrors this process" (line 254). Downsampling: "for a downsampling factor of 2, we aggregate each voxel's eight children into its channel dimension" (lines 271-274, DC-AE residual autoencoding). Released config shape_enc_next_dc_f16c32: FlexiDualGridVaeEncoder, model_channels [64, 128, 256, 512, 1024], num_blocks [0, 4, 8, 16, 4], blocks SparseConvNeXtBlock3d, 4 downsamples SparseResBlockS2C3d (space to channel), latent_channels 32.
- Latent: 16x down, 32 channels. "our VAE achieves a \emph{16$\times$ spatial downsampling}" (line 102); "$512^3$ outputs ($32^3$ latent resolution)" (line 353); Tab 1 "Ours 512 & 2.2K" tokens. At 1024: 64^3 grid, about 9.6K tokens.
- Decoder: mirror, 4 upsamples SparseResBlockC2S3d (channel to space), config FlexiDualGridVaeDecoder channels [1024, 512, 256, 128, 64]. Early pruning: "Before each upsampling step, the module predicts a binary mask $\boldsymbol{\hat{\rho}}\in\{0,1\}^8$ specifying the active child voxels of each parent node" (lines 295-296). Outputs the per voxel O-Voxel features above.
- Mesh: dual contouring style, no marching cubes. "we recover mesh surfaces by connecting dual vertices across intersected edges, forming quadrilateral faces among neighboring active voxels. Each quadrilateral can be adaptively subdivided into two triangles guided by the splitting weights" (lines 212-213).
- Training: stage 1 MSE/BCE on O-Voxel features plus KL; stage 2 adds rendered mask, depth, normal losses.

## Image to 3D generator

- Three stages (lines 336-339): "1) \emph{sparse structure generation}, which predicts the occupancy layout of the sparse voxel grid; 2) \emph{geometry generation}, which produces geometry latents within active voxels; and 3) \emph{material generation}, which synthesizes material latents aligned to the geometry structure." Stages 1-2 "largely follow the strategy of \cite{xiang2025structured}" (TRELLIS).
- Stage 1 decoder is TRELLIS v1's own: pipeline.json "sparse_structure_decoder": "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16" (dense 16^3 x 8 latent). Stage 1 DiT config: resolution 16, in_channels 8.
- Image: "Image conditioning features are extracted from DINOv3-L" (line 348), pipeline.json "facebook/dinov3-vitl16-pretrain-lvd1689m"; "Image prompts are integrated via \emph{cross-attention} layers" (line 799).
- Material stage: "shape information is provided as a condition by \emph{concatenating} it channel-wise with the input tensor" (line 800); table "In\_proj & Linear(32(+32), 1536)".
- Each DiT: "approximately 1.3B parameters (width: 1536, blocks: 30, heads: 12, MLP width: 8192)" (line 383); block "[AdaLN-single, SelfAttn(12x128), LayerNorm, CrossAttn(12x128), AdaLN-single, FFN(1536,8192)] x30"; RoPE (line 347); plain DiT, "discard the convolutional packing and skip connection designs" (line 349). "about \emph{4 billion} parameters in total" (line 106). Released: 5 DiTs (structure; shape 512 and 1024; texture 512 and 1024), 12 Euler steps each.

## Inference details (code, read 19 Dec 2026)

- Image encoder (trellis2/modules/image_feature_extractor.py, DinoV3FeatureExtractor): runs DINOv3 ViT-L/16 and returns the last layer's hidden states after a parameter-free layer norm, all tokens kept (class + 4 registers + patches), 1024 wide. Image resized by Lanczos, ImageNet normalisation. Called at 512 (32x32 + 5 = 1029 tokens) and at 1024 (64x64 + 5 = 4101 tokens). Unconditional input is zeros. Background removal is separate: BiRefNet (briaai/RMBG-2.0).
- Default pipeline "1024_cascade" (pipelines/trellis2_image_to_3d.py): structure DiT on the 512 tokens, 12 steps, guidance 7.5 on t in [0.6, 1.0]; ss decoder gives 64^3 occupancy, max-pooled to 32^3; shape DiT 512, then the shape decoder upsamples the cells to 64^3, max 49,152 tokens; shape DiT 1024 on the 1024 tokens, 12 steps, guidance 7.5; texture DiT 1024, 12 steps, guidance 1.0.
- Checkpoint sizes (HF): each DiT 2.58 GB bf16 (1.3B); shape and texture decoders 948 MB fp16 (0.47B each); encoders 709 MB (0.35B, not needed to generate); ss decoder 148 MB fp16 (74M).
- Time (README, one H100): 512^3 about 3 s (shape 2 + material 1), 1024^3 about 17 s (10 + 7), 1536^3 about 60 s (35 + 25); needs at least 24 GB. Decoding alone 0.077 s on an A100 (Tab 1).
