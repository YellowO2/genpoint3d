# What do single-view 3D reconstruction networks learn? (Tatarchenko et al., CVPR 2019)

Source: https://arxiv.org/abs/1905.03678

Compares networks that turn one picture into a shape with plain look-up, on 55 ShapeNet kinds, all shapes turned the standard way.

Mean overlap: AtlasNet .38, OGN .46, Matryoshka .47; the average shape of 500 groups picked by a picture classifier .46; the nearest taught shape .57. For most kinds the networks' scores are spread as the look-up's are. So such networks may recognise and not rebuild.

Causes they name: test shapes have near copies in training, and the standard turning makes look-up easy. In the camera's axes the networks drop a little and look-up more. They ask for the F-score over overlap.

For us: the same sickness, measured differently. They test new shapes of taught kinds and look-up scores well; ours has no near copies, so look-up falls to the average.

Read: the TeX, experiments and discussion.
