# SDFer (2612.07916, Dec 2026)

One untextured picture of one thing to its signed distance in one pass: TripoSR's backbone (LoRA) makes three feature planes, a 103K-parameter net reads them at any point.

- Loss: (f(q) - clamp(s, -0.1, 0.1))^2 + 1e-3 slope-one (finite difference) + 1e-3 normal. Only the truth is cut; cutting the answer too falls to a constant.
- Data: 100K Objaverse things, 10 views each, 32,768 points a step, 75% anywhere and 25% near the surface.
- 50 unseen GSO things (gso50_single): F@0.01 .550, TRELLIS .335, SAM3D .327, TripoSR .257; 0.11 s.
- Taken away (8K things): full .563, no slope-one .321, no normal .309, the lifting network frozen .264, inside/outside loss .119. Weighing the surface more did not help.
- What is frozen: the picture network (DINO ViT-B/16) stays frozen in every row, the full model included. "Frozen" in the row above is TripoSR's network that turns the picture's notes into the planes: it comes already taught on many things, and letting it adapt (LoRA) is what doubles the score. So it says nothing against frozen picture notes.
- Limits: "thin parts and small features are where SDFer performs poorly"; one thing at unit size, camera frame, grey renders at one fixed view, no real photos. No code link found.

For us: the only strong evidence that a signed distance of any form can be said in one pass, and the loss to copy. It has no place, turn or size, and a plane code is long, not a short list.

Read: method, experiments and ablations from TeX.

Added 29 Dec 2026: trained on 4 A6000 (48 GB), 32 views a step; LoRA rank 16 on every linear layer of TripoSR's 16 blocks, its upsampler tuned in full. It keeps the overall shape, hidden extents included, but smooths fine structure, loses cables and fills the gap between parts that overlap in the picture (failure section). Not tested by its authors on textured renders, real photos, clutter or other camera heights.
