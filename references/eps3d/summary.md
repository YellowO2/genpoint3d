# EPS3D (23 Dec 2026)

arXiv 2606.08980, ICML 2026, code github.com/Runsong123/EPS3D (not read). TeX read.

What it is: a frozen VGGT-like trunk (AnySplat) with a head for kind (512 numbers, copied from LSeg) and a head for which object (32 numbers, pulled to the mean of its SAM mask, pushed from others), drawn through Gaussians. The two are then coupled: kind is fed into the object feature (Sem2Ins), and neighbours by object feature are pulled to one kind (Ins2Sem).

- Ablation on Replica, kind mIoU / object mIoU: full 0.4833 / 0.3468; without Ins2Sem 0.4531 / 0.3388; without Sem2Ins 0.4821 / 0.3210. So each helps the other a little.
- ScanNet, 2 views, kind mIoU 0.6323 against Uni3R 0.5233.
- No depth or geometry score; the geometry trunk is frozen.
- Still indoor scenes only. Nothing on thin things. 8 A800, about 2 days.
