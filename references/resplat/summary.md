# ReSplat (arXiv 2510.08575)

Predicts Gaussians once, then one shared refiner updates them from the difference between their render and the input images.

Numbers, PSNR on DL3DV:
- table ablation_render_error: one pass 26.77; refined without the difference 27.19; pixel difference 27.90; feature difference 28.77; both 29.07
- table recurrent: 1 to 4 shared steps 28.17, 28.73, 28.96, 29.07; four steps with separate weights 28.71; one step with 4, 8, 12, 16 blocks 28.17, 28.30, 28.36, 28.40

For us: the gain comes mostly from the difference to the input, not from the render alone; the paper does not test the render alone. A second step beats more layers.

Read: ablation tables and their text. Not the code.
