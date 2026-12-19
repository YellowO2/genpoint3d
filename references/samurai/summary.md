SAMURAI (2411.11922, code out). Kalman-filter box prediction and motion-aware memory selection on SAM2, training free. Whole frame. MOSEv2: 46.5 vs SAM2 46.0 (B+).

How the motion guess is used (sec/3_method.tex): SAM 2 proposes several masks over the whole frame; the Kalman box only scores them, s_kf = IoU(predicted box, mask box), and the mask is argmax of a_kf*s_kf + (1-a_kf)*s_mask. The forecast ranks candidates; it does not limit where to look.

tab:abla_motion_weight (LaSOT AUC): a_kf 0 -> 72.67, 0.15 -> 74.23, 0.25 -> 73.76, 0.5 -> 72.92. A light motion weight helps, a heavy one hurts.
Attribute table, LaSOT fast motion AUC: SAM2.1-B 56.1 -> SAMURAI-B 62.5; SAM2.1-L 58.4 -> 63.9. LaSOT_ext fast motion: 46.1 -> 50.7. Fast motion is among SAM 2's weakest attributes.

Read: method section, ablation and attribute tables (20 Dec 2026).
