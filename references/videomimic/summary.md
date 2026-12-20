# VideoMimic

Source: arXiv 2505.03729, TeX in source/. Code: github.com/hongsukchoi/VideoMimic (851 stars).

What it does

A phone video of a person becomes a humanoid policy and a terrain mesh in IsaacGym (200 Hz); the policy sees an 11x11 heightmap.

Static scene

- Cameras and points from MegaSaM; metric scale and the human from the body model.
- Gravity from GeoCalib on the first frame.
- 0.1 m voxel filtering, then an NKSR mesh, holes filled by top-down ray casting; about 60 s for 300 frames.
- "We assume the scene can be represented as a single rigid mesh."
- The person is removed by a depth-gradient threshold and a crop of 2 m around the SMPL joints.
- Named failures: moving points leak into the mesh and bury the feet; drift leaves ghost layers.
