# PointOdyssey (arXiv 2307.15055, ICCV 2023)

Synthetic long-term point tracking data in Blender; generator code at github.com/y-zheng18/point_odyssey.

- Human motion: AMASS (outdoor), EgoBody and GIMO (indoor), all as SMPL-X sequences, retargeted to 42 artist characters (BlenderKit, Mixamo, TurboSquid) with the Rokoko toolkit (paper); the repo script retargets with the SMPL-X Blender add-on and the RSL retargeting add-on (render_human.py).
- Objects: GSO and PartNet rigid bodies thrown in by random force fields; characters are passive, props get kicked. No carrying, nothing parented to a hand or bone (render_human.py).
- Cameras: outdoor from SfM paths (MannequinChallenge in the repo); indoor by hand; ego views from a camera on a character's head (paper, repo README). render_human.py itself does not parent the camera to a bone.
- Means for us: the Blender plus SMPL-X add-on loading and the EXR render passes can be reused; the hand-object part is not covered.
- Read: paper through an html page reader (method and data sections), README and render_human.py through a page reader. No TeX source, no other repo files.
