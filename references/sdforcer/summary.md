# SDForcer

Source: arXiv 2612.12775 (8 Dec 2026). Code Voxoul/SDForcer, MIT: shape VAE training, encoding and reconstruction, built on TRELLIS.2; weights HF Voxoul/SDForcer.

What it does

The TRELLIS.2 O-Voxel shape VAE with corner queries: each active cell predicts its dual vertex and split weight from features at its 8 corners, trained with an extra cell-local distance field (unsigned distances also fed to the encoder). Same 16x downsampling and 32-channel latent; mesh extraction stays field-free.

Key numbers

- Toys4k-PBR at 512 (tab_main, tab_ablations): mesh distance 0.0296 fine-tuned TRELLIS.2 to 0.0283 (4.4% lower, lower on 96% of shapes); 8.4% and 14.4% lower than official TRELLIS.2 at 512 and 1024 (abstract).

For our design

- A drop-in TRELLIS.2 shape VAE with a little better geometry, mainly on hidden inner surfaces and thin parts; small gain, worth a swap only if decoder error shows in our shape score.

Read: abstract, ablation table, README. Not read: method in full, supplement.
