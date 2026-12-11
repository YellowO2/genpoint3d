# BLIP-3D

Source: Salesforce, arXiv 2612.04855

What it does

Three flows from text or 1 to 4 unposed images, on the TRELLIS.2 structure stage.

Details, copied from the old README

- BLIP-3D (Salesforce, arXiv 2612.04855): three flows out (weikaih/BLIP-3D; the unified one soon) / training code out / code CC BY-NC 4.0, weights licence unstated / text or 1 to 4 unposed images / TRELLIS.2 structure stage (16^3 x 8 latent to 64^3 occupancy), then geometry and material latents at 512 / 1.29B per flow; training the structure flow about 135 GB a GPU at batch 8 / more views help the back (opposite-side similarity .804 to .858); no partial points.

For our design

No partial points, so not a shape prior for us.

How much was read

Repo page read (5 Dec 2026).
