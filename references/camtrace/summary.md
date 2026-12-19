# CamTrace

Source: arXiv 2612.22282 (14 Dec 2026), TUM and Oxford. Code oscarbreiner/camtrace, MIT (head search, readout, evaluation).

What it does

Training-free placement for voxel image-to-3D generators (TRELLIS, TRELLIS.2, Amodal3R, Hi3DGen, SAM 3D). Some cross-attention heads link each generated voxel to the image patch it projects to, with no correspondence loss. Heads are ranked once per generator, without labels, by how well their links fit one camera (about 20 images). At generation, links from the top heads are pooled over flow steps and PnP-RANSAC gives the camera, with depth (MoGe-2) for scale. 0.5 to 0.6 s per object on one CPU thread.

Key numbers

- ADT, 1,031 instances, MoGe-2 depth (tab scene_sam3d_adt_moge), SAM 3D meshes: CamTrace ADD-S@0.1 0.946, ICP-Rot 10.3 deg; SAM 3D's own pose 0.925, 11.5; GigaPose 0.902, 15.9; FoundationPose 0.695, 20.1.
- SA-3DAO, TRELLIS.2 meshes (tab scene_generators_moge): CamTrace 0.61, 30.8 deg; best other (SAM-6D / GigaPose) 0.49, 34.7.
- Error grows with occlusion; above 20% hidden it ties SAM 3D's pose (limitations).

Quotes

- "cross-attention already encodes the camera pose needed for placement" (abstract)
- "The readout needs latent tokens at fixed 3D positions" (limitations)

For our design

- Our TRELLIS.2 cube is built from fused depth, so it is placed already; CamTrace matters where the generator imagines the unseen side and its frame must be tied back to the scene, and as a cheap pose start for a generated shape against a frame.
- On ADT with a generated mesh, FoundationPose is the weakest of the five pose methods; a hint for our FoundationPose reference.

Read: method, scene composition protocol, limitations, two tables; README. Not read: appendix.
