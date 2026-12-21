# GEODE (arXiv 2612.01731, Dec 2026)

2D amodal completion: from an image and an object's visible mask, the whole object's look and outline. Built on the pix2gestalt diffusion model, with a second head that denoises the whole outline as a signed distance field and steers the colour head.

- Latent is [RGB latent 4ch ; SDF of the whole mask 1ch, pooled to latent size, scaled by 4]. A shared UNet has a shape head and an RGB head; shape features modulate the RGB branch by FiLM; half the time a detached one-step shape guess is fed back (Sec. 4.2).
- Frozen CLIP image embedding and VAE latents of the image and mask as conditions; the completion model is fine-tuned on the pix2gestalt 837K pairs, 10 epochs, 2 A100.
- 8 DDIM steps, guidance 3, 3 samples voted, 256².
- Comparison table, mIoU whole / hidden part, zero-shot: COCO-A 83.93 / 54.98 vs pix2gestalt 81.75 / 52.22; BSDS-A 84.24 / 56.08 vs 82.42 / 55.97; KINS 75.91 / 37.37 vs 74.08 / 22.62. Full GEODE with a decoder trained on COCO-A: 91.99 / 73.40.
- "shape estimate guides appearance synthesis at every denoising step" (Sec. 4.2).
- No code, no weights; no other paper reports it yet.

For us: in 2D too, the gain comes from making the outline first and letting it steer the look, like TRELLIS's filled cells before detail.

Read (by a sonnet agent): method, setup, tables, ablation of GEODE_arXiv.tex.
