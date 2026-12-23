# X-Distill (23 Dec 2026)

arXiv 2110.12516, BMVC 2021. TeX read.

What it is: self-supervised driving depth. In training only, a very small network must read a segmentation out of the predicted depth map, taught by a segmentation network. Kind only, not which object.

- KITTI Eigen, Monodepth2 ResNet50: AbsRel 0.110 to 0.106, RMSE 4.642 to 4.580, delta1 0.883 to 0.888.
- Groups (as_grouping), AbsRel: 2 groups 0.108, 4 groups 0.106, all 19 Cityscapes classes 0.110. The 4: thin things (poles, lights, signs), people and vehicles, background, ground.
- Other networks: ResNet18 0.115 to 0.111, DONNA 0.115 to 0.109, HR-Depth 0.109 to 0.108.
- Thin things are their own group, but there is no score on them, only pictures.
