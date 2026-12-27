# ZipTok3D (2609.01740, AAAI 2027)

A shape autoencoder with 1 to 4 tokens of 32 numbers; the decoder goes over them 5 times.

- TRELLIS data, IoU: 1 token 75.18, 4 tokens 75.31, COD-VAE 64 tokens 75.75, COD-VAE 2 tokens 45.85, VecSet 512 tokens 71.47. ShapeNet, 1 token 96.8.
- Still wrong: small bumps, thin supports, roofs. The fifth pass mostly sharpens thin parts.
- Not tested on shapes from another set (Toys4K left out on purpose), so 32 numbers may lean on known shapes.
- Code ziplab/ZipTok3D, no licence shown, no weights.

For us: the list can be short. It does not show a network can say it from pictures.

Read: method and tables from TeX.

From the code: inside or outside only (two-class loss, 1.0 anywhere + 0.1 near the surface), encoder and decoder, three planes of 128 x 128, 6 layers looped up to 6 times, 4,096 spots, lr 1e-4, batch 56, 100 epochs. Too heavy to train on a few shapes.
