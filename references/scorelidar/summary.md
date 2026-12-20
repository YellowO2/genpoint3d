# ScoreLiDAR (2412.03515)

Distills the LiDiff scene-completion diffusion model (50 steps) into 8, 4, 2 or 1 steps with score distillation plus a structural loss on scene and point level.

Numbers (SemanticKITTI, table completion1, refined): LiDiff CD 0.375 at 30.55 s; ScoreLiDAR CD 0.342, JSD 0.399 at 5.37 s (8 steps). KITTI-360 (completion2): CD 0.452 versus 0.517.
Steps (ablation2, refined): 4 steps CD 0.326, 3.23 s; 2 steps 0.403, 1.85 s; 1 step 0.548, 1.10 s. Without the structural loss (ablation1): 0.419.

For us: 8 steps lose nothing, 1 to 2 steps do. The distillation needs a trained teacher and an extra loss, not just the step cut.
Read: experiment sections and tables from TeX.
