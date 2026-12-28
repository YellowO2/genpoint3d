# BVHMesh (2612.33031)

A picture in, a compact triangle mesh out, all triangles at once. Code and weights out, MIT: github.com/sig-pku/BvhMesh.

- How: two flow-matching stages (1.3B each, from TRELLIS.2, 25 steps each) on DINOv3 say triangles sorted into nested boxes; a last step joins their edges. Not one pass; 14.8 s on an RTX 5090.
- Toys4K, unseen, 1,373 meshes, picture in: Chamfer 53.54 with 5,965 faces; TRELLIS 58.12; TRELLIS.2 52.86 with 6.6M faces; LATO.2 58.74; MeshFlow after TRELLIS 60.36; BPT 108.50.
- Flat triangles, so curves cost many. Keeps openings and thin parts.
- Not solid: 22.44% of edges are open when made from points, 28 loose parts on average.

Read: method, results, limits. Nothing was run.
