MCTrack (2409.16149): unified tracker for KITTI, nuScenes, Waymo; nuScenes test AMOTA 76.3.
- Where: detector over the whole scene; Kalman CV.
- Jump: cost Ro_GDIoU (BEV rotated IoU with GIoU and DIoU terms) computed twice: track predicted forward by its velocity and detection moved backward by its detector velocity, cost = alpha * forward + (1 - alpha) * backward (3_MCTrack.tex, back_predict equations). Same idea as CenterPoint back-projection. Table nuScenescompare (CenterPoint dets): GIoU 73.7, DIoU 73.1, Ro_GDIoU 74.0.
- Re-found: two-stage matching from different views: BEV (Hungarian) then range-view SDIoU (greedy); RV stage +0.2 to 0.7 MOTA on KITTI.
Read: method, ablation tables, abstract. Max age not read.
