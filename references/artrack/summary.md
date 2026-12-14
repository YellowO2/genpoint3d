# ARTrack and ARTrackV2 (CVPR 2023, CVPR 2024): sequence-level training on own boxes

What it does: tracking as coordinate-sequence generation. Training uses the model's own previous boxes as input to the next frame, then a parallel step against GT.

Recipe (code, lib/train/trainers/ltr_seq_trainer_v2.py, actors/artrackv2_seq.py):
- actor.eval(), then torch.no_grad() explore over the whole sequence frame by frame, storing own predicted boxes and features, detached.
- actor.train(), then a parallel pass over the stored frames, previous-box window (PRENUM 7) built from own predictions, loss against GT, backward, clip_grad_norm 100, step.
- No gradient through the rollout. slt_loss_weight 15. Batch 8, LR 8e-5, 40 epochs (256 model).

Key numbers (ARTrackV2 tab:summary, GOT-10k AO): ARTrack 73.5 at 26 FPS; pure encoder 71.0 at 116 FPS; plus appearance 74.2; plus confidence 74.7; plus masking 75.2; plus reverse-sequence augmentation 75.9 at 94 FPS. Training 32-frame sequences, 960 per epoch, 60 epochs, 8 A6000. No own-versus-GT ablation found in the TeX.

Quote (ARTrack): per-frame training gives "an objective mismatch with inference".

For our design: our post-training (no_grad whole-clip rollout, then parallel step from own starts) is the same recipe as ARTrack. Cost in ARTrack is about one extra forward pass per frame, same as ours.

Read: ARTrackV2 TeX sections 3 and 4, ARTrack repo trainer and actor code. ARTrack v1 paper not read (no TeX).
