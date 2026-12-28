# TripoSR (2403.02151)

Feed-forward LRM: image to triplane NeRF to mesh, under 0.5 s on an A100. Trained on a curated CC-BY Objaverse subset. MIT licence, weights out.

GSO, CD / FS@0.1 / FS@0.2 / FS@0.5: TripoSR 0.111 / 0.651 / 0.871 / 0.980; TGS 0.122 / 0.637; OpenLRM 0.180 / 0.430; ZeroShape 0.160 / 0.489; One-2-3-45 0.227 / 0.382. OmniObject3D: CD 0.102, FS@0.1 0.677.

Hidden sides are the weak point: later papers (SPAR3D) show a regressor blurs them, and FlashVDM's ULIP-I/Uni3D-I table puts it at 0.064 / 0.143 against 0.13 / 0.315 for Hunyuan3D-2.

The lifting part, from the paper's Table of the architecture and the released config and code (29 Dec 2026): 3 x 32 x 32 learned questions, 1,024 numbers each, through 16 layers (each: the questions hear each other, then cross-attend to the picture notes, then think), then an upsampler to three planes of 64 x 64 x 40, then a small reader. The picture notes are a plain list of 768-number tokens from DINO ViT-B/16; the code puts no limit on how many. The whole weights file is 1.68 GB, picture network included. Runs in about 6 GB (its README).

Real3D (2406.08479, ICCV 2025) is the same network taught further: 40,000 steps on Objaverse to settle its random size, then on single real photos; +0.74 PSNR on average over TripoSR, no geometry score. Code out without a licence file, weights tagged MIT on Hugging Face (hwjiang/Real3D). It still wants a cut-out, centred thing.
