3DGSim (TeX grep-read: method, training, dataset, ablation)

What it does: learns 3D physics from multi-view video. An MVSplat encoder gives 3D Gaussians, a PTv3 with temporal merging predicts the next state, rendered with 3DGS and scored by PSNR. Not a pose-based rigid benchmark, no MOVi RMSE. The paper says code and a dataset are released.

For our design: shows learning dynamics from rendering, but it needs multi-view input and gives no object poses.

Read: method, training, ablation only by grep. Repo and licence not checked.
