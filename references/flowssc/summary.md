# FlowSSC (2601.15250)

Monocular semantic scene completion with a shortcut flow model, one step possible. Not LiDAR.
Table ablation_steps (val, IoU / mIoU, latency): 1 step 56.98/19.55, 66 ms; 2: 56.63/19.52, 131 ms; 4: 56.15/19.37, 261 ms; 8: 55.68/19.19, 518 ms; 16: 55.54/19.07, 1044 ms. More steps do not help here.
Table sem_kitti_test: IoU 56.97, mIoU 19.52 versus ET-Former 51.49/16.30.
Caveat: refiner ablation columns look swapped in the TeX; claims look generous.

For us: the only one-step SSC found. Shortcut training makes one step as good as many.
Read: abstract, experiments, test table.
