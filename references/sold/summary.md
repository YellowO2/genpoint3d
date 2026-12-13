# SOLD

Source: arXiv 2410.08822, Slot-based Object-centric Latent Dynamics (TeX read: method, results, appendix implementation)

What it does

An object-centric world model for robot RL. SAVi gives slots (pretrained on about 1M frames for 400k steps, then fine-tuned, not frozen). The dynamics model is OCVP-Seq with actions as input. Actor and critic train on imagined slot rollouts, horizon 15.

Key numbers

- Slot to slot: 4 layers, 8 heads, token dim 256, MLP 512, sequential relational plus temporal attention (appendix implementation table).
- Training: N seed frames as context, then autoregressive prediction with no teacher forcing, "so that the dynamics model learns to handle its own imperfect predictions" (Section 3). Loss is the slot MSE to the encoder slots of the true frame plus image reconstruction MSE, summed over the rollout. Gradient clip 3.0 for the transition model, lr 1e-4.
- Size: 12M parameters in total, one A100 40 GB. The non-object-centric baseline has about 60M.
- Slots: 2 to 10 slots of dim 128, learned initial slots (more stable than random). The background gets a slot (appendix experiments), rolled forward like the others. Unused slots stay empty.
- Hidden frames: the red target stays correctly predicted while occluded (Section 4). The actor attends to a target last seen 15 steps earlier, helped by ALiBi recency bias that the model learns to overcome. No separate occlusion ablation.
- Results: on the Distinct tasks (relational reasoning) it gets more than double the second best method (success table).

For our design

Own-rollout training plus slot MSE plus image loss is the same recipe as SlotFormer. Background is a normal slot. No gate against the image: occlusion is handled only by the long history.

How much was read

Method, results text, implementation appendix. Not read: related work, the success rate table cell by cell, extra experiments in appendix d.
