# FLM-Occ (2606.21373)

One picture of a room to the whole room as 32 to 1024 superquadrics or Gaussians, each with a class; no notion of an object. A first mixture is refined by a network reading the picture.

Taught by the likelihood of the occupied voxels under the mixture. Section 3 shows why: scoring each voxel right or wrong gives a far shape almost no pull, the likelihood does.

Numbers on Occ-ScanNet: 32 superquadrics IoU 65.3, against 53.6 to 54.9 for EmbodiedOcc with 16,200 Gaussians and 62.8 for SplatSSC with 1,200 (tab:quan). With 32 pieces superquadrics beat Gaussians 65.3 to 57.1; with 1024 it is 71.7 to 71.2 (tab:kernel).

For us: a whole scene as a few solid shapes with no objects, in one pass. Limits: needs true occupied voxels, coarse voxels, rooms like the training ones, one still picture, no motion.

Read: method, main tables, kernel ablation. No code read; no score on an unseen dataset found.
