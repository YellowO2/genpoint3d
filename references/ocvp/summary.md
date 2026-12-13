# OCVP

Source: arXiv 2302.11850, Object-Centric Video Prediction via Decoupling of Object Dynamics and Interactions (TeX read in full, 4 pages)

What it does

Predicts the next slots from a slot history. Each transformer block has relational attention (across slots at the same time) and temporal attention (one slot over its own history). Seq runs the two one after the other, Par runs them side by side. The prediction is a residual on the last slots.

For our design

The split gives one place for "what this object did" and one for "what the others do to it", which is the shape of our guess plus interaction. SOLD (2410.08822) uses OCVP-Seq as its dynamics model. The paper has no cost table and no appendix, and the background is just another SAVi slot.

How much was read

The whole paper. Exact ablation numbers are in the paper tables, not copied here.
