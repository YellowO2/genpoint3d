# Atlas, NeuralRecon and why depth maps won

Sources: Atlas 2003.10432 (2020), NeuralRecon 2104.00681 (2021), SimpleRecon 2208.14743 (2022), FineRecon 2304.01480 (2023).

What they do

Atlas and NeuralRecon take a video with the cameras given, throw each picture's notes into a grid of cubes along the camera rays, and a 3D network says the signed distance in each cube. No depth map in between. The room comes out as one fused still surface, floor and walls included. No separate shapes (Atlas adds class labels), no moving things. Atlas fills some gaps: it "learns to fill holes that are missing from the ground truth"; NeuralRecon does it piece by piece while the video runs.

Why depth won, in the authors' words

- SimpleRecon: volumetric methods "rely on expensive 3D convolutional layers"; good depth per picture, with a strong picture network, plus plain fusion does better. ScanNet mesh F: Atlas 0.636, NeuralRecon 0.619, SimpleRecon 0.671; Chamfer 7.38, 7.11, 5.81 cm; per new frame 382, 90, 72 ms
- FineRecon: the direct surface is "often coarse without fine geometric details", so it feeds depth in
- NeuralRecon itself calls Atlas "over-smoothed" and its own completeness "inferior" to depth methods

So depth won on fine detail and cost on the seen surface. These tables do not grade the unseen back, where Atlas argues depth fusion "cannot reconstruct partially occluded geometry".

The 2026 return: Fus3D (single things) and IVGT (rooms), both on VGGT's notes.

Read: method, tables and the reasons given, in TeX. Not read: supplements, code.
