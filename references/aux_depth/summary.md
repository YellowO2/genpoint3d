# Does knowing objects make the depth better

Sources read for this question: 2501.12824 (aux_depth/, segmentation or class names beside depth), 2112.01521 (inst_conv/), 2512.04734 (mt_depth/), and tables from och3r/, lari/, nova3r/, uni3d/, depth_anything_v1/, depth_anything_3/.

Object shape or place

- OCH3R tab:ablation_multi_task (PACE val, tabletop): depth delta1 95.6 with all heads, 88.2 without the per-pixel object coordinates, 91.1 without categories, 95.2 without the whole-shape Gaussians. The one clean gain found. 1.4B parameters, 32 H100, no code.
- Learning the hidden surface did not help the seen one: LaRI on real SCRREAM, seen chamfer 0.057 and F 0.589 against 0.035 and 0.786 for MoGe, whose weights it starts from (tab:multi_dataset_overview); NOVA3R seen 0.043 against MoGe 0.035.

Class names or masks

- Depth Anything v1 section 3.3: 4K classes, shared encoder, "we still could not boost the performance of the original MDE model"; no number given.
- Depth Anything 3 (3-approach, teacher): sky and object masks with an MSE loss, because truth is undefined there. Not objects one by one; no ablation of it found.
- 2501.12824, frozen DINOv2 ViT-G, one shared decoder, AbsRel x 10^4. Same images with both labels (tab:mde_same_alpha09), depth alone to with segmentation: NYUv2 809 to 838, SUN 1128 to 1161, Taskonomy 1506 to 1606, DIODE Out 5820 to 6040, Matterport 1874 to 1856, DIODE In 3588 to 3554: worse on 4 of 6. With extra images (tab:mde_mix6_alpha09): NYUv2 755, SUN 1069, Matterport 1793, DIODE In 3451 better, Taskonomy 1567 and KITTI (605 to 646) worse. So the gain comes with more images.
- Uni-3D Table 1: better segments than Dahnert, depth RMSE 0.12 against 0.10 (different backbones).

Edges

- 2112.01521 tab:nyu_sotacomp (NYUv2, features not mixed across superpixel edges): edge accuracy better on three networks (SharpNet 3.041 to 1.961 px), whole depth slightly worse (AbsRel 0.116 to 0.124, 0.112 to 0.117, 0.110 to 0.121). Superpixels, not objects.
- MT-Depth: depth completion with given YOLO masks; RMSE 1416.7 to 389.5 but MAE 61.1 to 65.6 on Virtual KITTI 2. Needs sparse depth.

Thin things

No paper read measures poles or trees with and without object knowledge. MoGe-3, SurGe and Depth Pro 2 fix them by decoder, loss, data and resolution.

How much was read

Tables and method of the three; not read: RoSAMDepth (CVPR 2026), InstanceDepth (ICCV 2025), X-PDNet 2309.08424, MTV 2601.13886, 2602.05330, Amodal Depth Anything (ICCV 2025).
