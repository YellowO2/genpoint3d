# Mask DINO

arXiv 2206.02777, CVPR 2023. TeX read 24 Dec 2026 for how its queries start; RF-DETR-Seg and EdgeCrafter follow it.

The encoder's tokens are scored by class; the top ones become the queries, and their own first masks give the starting boxes. Masks: dot of a query with a 1/4 pixel map made from the backbone and the encoder. For panoptic, background regions get no box.

Mask AP after decoder layer 0 / 3 / 6 / 9 (tab:dec_test): picked from the picture 39.6 / 44.0 / 45.9 / 46.0; Mask2Former's learned queries 1.1 / 42.3 / 43.3 / 43.7. The two also differ in the rest of the method.
