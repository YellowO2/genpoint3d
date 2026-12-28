# TriSplat (2605.26115)

Several pictures, no poses, to triangles in one pass, no denoiser: .57 s for 6 pictures on an H100. Code (github.com/ziplab/TriSplat) and weights (lhmd/TriSplat) out, MIT.

- How: a depth-like point map says each triangle's place, one triangle per pixel, turned to lie on the map's normals. So the triangles are tied to pixels.
- Trained on rendered pictures against true ones, with normals from a teacher.
- 6 pictures, RE10K: Chamfer .190, F1 .622, against YoNoSplat's .267 and .443 (tab:main_re10k). ScanNet, unseen: normals off by 27.9 degrees.
- Seen side only. A loose heap of triangles, not joined, not closed; loads in Isaac Sim and Unity as a mesh (conclusion).

Read: method, results, limits. Nothing was run.
