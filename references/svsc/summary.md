# Single-View Shape Completion for Robotic Grasping in Clutter (arXiv 2512.16449)

Read from the TeX in source/ (root.tex): abstract, method, dataset, training, the Chamfer table. Real-robot table only glanced at.

## What it does

A grasping pipeline: LangSAM mask, masked depth to partial point cloud, Diffusion-SDF shape completion, GraspGen grasps on the completed shape. The shape model is a retrained Diffusion-SDF (GenSDF encoder, VAE, latent diffusion that predicts the clean latent), one checkpoint per category (apple, bottle, bowl, box, can, hammer).

## Facts asked for

- Representation: SDF with a latent VAE (Diffusion-SDF).
- Size and time: not reported. Training about three days per category on one A40, 3 stages as in Diffusion-SDF.
- Conditioning: the partial point cloud through the Diffusion-SDF conditioned pipeline; objects in arbitrary orientation (random rotations in training).
- Seen part kept exact: no.
- Data: not Objaverse, on purpose (household categories too thin): 3DNet, ShapeNetCore, HouseCat6D, a few hundred meshes per category. Partials by virtual camera raycasting.
- Code and weights: none found.

## Numbers

Table on ReOcS real data, Chamfer in mm (bottle / box / can), easy: ZeroGrasp 10.44 / 8.92 / 7.92, ours 16.75 / 11.49 / 14.90. Hard: ZeroGrasp 10.12 / 10.21 / 9.28, ours 16.90 / 15.23 / 17.53. Success of reconstruction: ZeroGrasp 62 to 70 percent, ours 100 percent. So the diffusion model is worse than ZeroGrasp when ZeroGrasp works.

## For the design

Not useful as a method: per category, small data, worse than ZeroGrasp. Only evidence that category-free completion (ZeroGrasp, Objaverse-scale) is the better direction for grasping, and that real clutter needs masks and robust partials.
