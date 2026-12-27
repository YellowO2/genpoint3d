# CoLa3D (2611.03533, NeurIPS 2026)

One picture to a scene of separate things: the whole scene is one grid code (TRELLIS.2 tuned to scenes), learned queries each pick their cells, one shared reader decodes each, all in the scene's frame.

- 6 blocks: queries see each other, frozen DINOv3 and the code. 8 queries by default, 20 for crowded scenes. A cell may belong to several.
- Loss: one-to-one matching, mask BCE and dice averaged per thing, plus a push apart between queries. Shape itself is not graded in this stage.
- Taken away (thing CD / IoU): full .0318 / .691, no push apart .0353 / .670, one owner per cell .0394 / .657, no Utonia .0492 / .648.
- Scenes of 9 to 20 things: scene CD .0093 against SAM 3D .0112, but per thing .0826 against .0698.
- At the end queries over 0.5 IoU are still fused. Thin or tightly packed things fall in one cell.
