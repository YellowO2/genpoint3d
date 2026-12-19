MOTIP (arXiv 2403.16848, CVPR 2025, "Multiple Object Tracking as ID Prediction"), code MCG-NJU/MOTIP, cloned at references/motip/repo. No newer DanceTrack leader with code was confirmed by search (MATR, arXiv 2509.21715, reports 71.3 HOTA with extra data; its code was not checked), so MOTIP is the pick.
It does not carry queries. Deformable DETR detects every frame; an ID decoder reads the history of past detections' output embeddings, each tagged with an ID embedding, and predicts an ID (a class from 50) for each new detection.
DanceTrack HOTA 69.6 with trajectory augmentation (DetA 80.4, AssA 60.4), 65.2 without, from docs/MODEL_ZOO.md; docs/GET_STARTED.md says run-to-run noise about 1.5.

a. Start/update: no track query. Each frame the DETR detect queries (300, learned) give output embeddings and boxes; trajectory_features are those embeddings of earlier frames, passed through models/motip/trajectory_modeling.py (FFN adapter residual + LayerNorm + FFN) and ID embeddings from word_to_embed (id_decoder.py). Tracks are kept as buffers in models/runtime_tracker.py:_update_trajectory_infos. Newborn: NEWBORN_THRESH 0.6, ID_THRESH 0.2, DET_THRESH 0.3, MISS_TOLERANCE 30 (config), assignment object-max.
b. No reference point or box carried; boxes come fresh from DETR each frame (box refinement is the standard Deformable DETR one with DETR_WITH_BOX_REFINE True).
c. Gradient through time: none for tracks, since there is no recurrent state. Clips of SAMPLE_LENGTHS 30, interval 4, no curriculum (SAMPLE_STEPS [0]). DETR_NUM_TRAIN_FRAMES 4: only 4 random frames of the clip get DETR gradients, the rest run under torch.no_grad (train.py:train_one_epoch); history embeddings from those frames feed the ID decoder.
d. Motion prior: none (no Kalman); only relative temporal position bias in id_decoder.py (REL_PE_LENGTH 30). Trajectory augmentation: occlusion prob 0.5, switch prob 0.5, 6 ID groups (AUG_NUM_GROUPS).
e. Losses: DETR focal class coef 2, L1 5, GIoU 2, aux loss on decoder layers (DETR_AUX_LOSS True); ID loss cross entropy (USE_FOCAL_LOSS False) weight 1.0 (models/motip/id_criterion.py), normalised by number of ids; the ID decoder has 6 layers, USE_AUX_LOSS False.
f. Training (configs/r50_deformable_detr_motip_dancetrack.yaml, train.py): AdamW, lr 1e-4, backbone x0.1, ref/offset x0.05, weight decay 5e-4, 1 epoch warmup, 10 epochs, MultiStepLR [6,9] gamma 0.1, grad clip 0.1 applied separately to DETR and other params (SEPARATE_CLIP_NORM), batch size 1 per GPU, 8 GPUs, DETR pretrained on DanceTrack first. Query drop/insert: replaced by the trajectory occlusion and switch augmentation.

How much was read: configs/r50_deformable_detr_motip_dancetrack.yaml, docs/MODEL_ZOO.md, docs/GET_STARTED.md (grep), models/motip/trajectory_modeling.py, id_criterion.py, id_decoder.py (grep), models/runtime_tracker.py (grep), train.py (optimizer, train loop, clip).

For us, training settings: the LR schedule and EMA here are for the final run only; the design-stage runs keep a constant LR (README, "Which training settings ... belong to which runs").

Local read, confirmed in code: the same MSDeformAttn (repo/models/deformable_detr/ops/modules/ms_deform_attn.py) with DETR_NUM_FEATURE_LEVELS 4, DETR_DEC_N_POINTS 4, DETR_ENC_N_POINTS 4 (config). Decoder branch at deformable_transformer.py line 333: 4-d reference boxes use box-scaled offsets (ref_xy + offsets / n_points * wh * 0.5). The ID decoder never reads pixels; only DETR queries (300) do, locally.

TeX read 20 Dec 2026 (sec/4_exp.tex, X_suppl.tex):
- Learned matching against hand ReID, DanceTrack val (tab:formula): one-stage ReID cosine with Hungarian 50.6 HOTA (AssA 34.7), contrastive with Hungarian 52.6, ID prediction 59.5 (AssA 47.2). With frozen DETR: ReID 29.4, ID prediction 55.4.
- Components (tab: self, hung, aug): plain 57.7, with self-attention and trajectory augmentation 62.2.
- No motion prior or position gate: the ID decoder sees only past detections' embeddings with ID tags and relative time.
- Cost: 12.7 FPS whole model (Deformable DETR R50 included), 22.8 FPS at FP16 (tab:supp-inference-speed). Training on DanceTrack under one day on 8 RTX 4090 (Sec 4, implementation details).
For us: the ID decoder sits after the detector and reads only its per-object output embeddings, so it would sit after find, on find's per-mask outputs.
