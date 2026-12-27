# MegaSynth (CVPR 2025)

Whole made-up rooms, no meaning, to pretrain a many-view reconstruction model. A box of 17 to 30 by 10 to 15 high; 2 to 5 large object boxes, 4 to 8 small (half on the ground, half on large ones), things on roof and walls, sticks, plates, wireframes. Each large box holds 4 to 9 primitives, others 2 to 5 (cube, sphere, cylinder, cone, equal chance), so about 50 to 100 shapes a room by our count. Height fields on most. Sun, 2 to 5 bulbs, lit sticks. 700K rooms, 48 views, Cycles, 10K CPU cores for 3 days.

Order of training: pretrain on made-up rooms at LR 4e-4, stopped early (75K of 120K steps), then fine-tune on 6,723 real DL3DV scenes at 1e-4. Longer pretraining at a low rate overfits the made-up look and the fine-tuning then fails.

Hypersim PSNR (tab ablation_training_paradigm): real only 23.89, made-up only 21.50, mixed half and half 25.33, pretrain then fine-tune 25.46.

What mattered (Hypersim, made-up only then after tuning): uncontrolled rooms 17.18, 18.44 and training breaks; controlled 18.71, 21.87, still breaks; with a loss on the true geometry 20.72, 25.12, stable; 100K to 700K rooms 21.07, 25.46.

Against other made-up data, DL3DV PSNR: real 18.31, plus Kubric's SRT scenes 18.28, plus Front3D 18.40, plus MegaSynth 19.58. Depth Anything V2 tuned on it: Hypersim AbsRel 0.213 to 0.158.

Code: github.com/hwjiang1510/MegaSynth, with the room generator, bpy 3.6, CC BY-NC-SA 4.0. Saves the primitives' parameters. The released demo uses one material per room, since the Adobe materials are not public.

Read: method, tables, supplement, rebuttal, code in part.
