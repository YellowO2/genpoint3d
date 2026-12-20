# Distillation-DPO (2504.11447)

Distills LiDiff with preference pairs (teacher outputs ranked by a metric) instead of plain score distillation.

Numbers (SemanticKITTI): table completion1, 8 NFE CD 0.414 (refined 0.354) at 3.28 s versus LiDiff 17.75 s.
Table ablation1 (refined CD): 8 NFE 0.354; 4: 0.429; 2: 0.475; 1: 0.645 at 0.69 s.
Ablation5: plain score distillation 0.419, teacher 0.375, DPO 0.354. Ablation3: a stronger teacher gives student 0.343. Ablation4: JSD as the preference gives 0.444.

For us: same picture as ScoreLiDAR. Eight steps beat the teacher, one step is clearly worse.
Read: sec/5exp.tex tables.
