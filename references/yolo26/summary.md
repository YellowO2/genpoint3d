YOLO26 (Ultralytics, arXiv 2606.03748, repo ultralytics/ultralytics, cloned 13 Dec 2026)

What it does: anchor-free dense detector on P3-P5. Each grid cell predicts 4 distances to the box edges. The end-to-end mode has a second one-to-one head (no NMS) trained next to the one-to-many head. No DFL in YOLO26.
Numbers (docs/en/models/yolo26.md): 40.9-57.5 mAP on COCO with NMS, 40.1-56.9 NMS-free, 1.7-11.8 ms on T4 TensorRT.

a. Box parametrization: cfg/models/26/yolo26.yaml sets reg_max: 1, so no distribution; nn/modules/head.py Detect.__init__ builds box branch Conv3-Conv3-Conv1x1 giving 4*reg_max outputs per cell. utils/tal.py dist2bbox turns left/top/right/bottom distances from the anchor point (cell centre) into xyxy. Single pass, no iterative refinement, no per-layer detach. Only the one-to-one branch gets detached backbone features (head.py Detect.forward: x_detach).
b. Losses: utils/loss.py BboxLoss.forward: CIoU term weight box 7.5, plus (reg_max=1) L1 on ltrb distances normalised by image size, weight dfl 1.5 (default.yaml), cls 0.5 (BCE). Weights per assigned cell are the TAL target scores. Pixels for IoU, normalised for L1. E2ELoss (loss.py): one2many TAL topk 10, one2one topk 7 then 1; total = o2m*loss_m + o2o*loss_o, o2m decays linearly from 0.8 to 0.1 over the epochs.
c. Queries: none. Dense anchors on grid, assignment by TaskAlignedAssigner (utils/tal.py), no learned queries, no denoising, no query positional encoding.
d. Sampling around the box: none; each cell sees only its 3x3 conv receptive field on its level.
e. Training (cfg/default.yaml, engine/trainer.py): optimizer auto -> MuSGD lr 0.01 momentum 0.9 nesterov if iterations > 10000 else AdamW lr = 0.002*5/(4+nc) (build_optimizer); weight decay 5e-4 on weights only, none on bias/BN; lrf 0.01 (linear to 1% unless cos_lr); warmup_epochs 3, warmup_momentum 0.8; epochs 100, batch 16, nbs 64 (gradient accumulation to 64); grad clip max_norm 10.0 (optimizer_step); ModelEMA decay 0.9999, tau 2000 (utils/torch_utils.py); close_mosaic 10.

How much was read: cfg/models/26/yolo26.yaml, cfg/default.yaml, nn/modules/head.py (Detect, grep of the rest), utils/loss.py (BboxLoss, E2ELoss, bbox_decode), utils/tal.py dist2bbox, engine/trainer.py (build_optimizer, optimizer_step), utils/torch_utils.py ModelEMA init, docs/en/models/yolo26.md header. Not read: TaskAlignedAssigner internals, augmentation, per-size AP table (only the range).

For us, training settings: the LR schedule and EMA here are for the final run only; the design-stage runs keep a constant LR (README, "Which training settings ... belong to which runs").
