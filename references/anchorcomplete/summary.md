# AnchorComplete

Source: arXiv 2611.03228 (Nov 2026), TeX in source/. Code: "plan to release", no repo found (20 Dec 2026).

What it does

Scene completion from sparse views with both TRELLIS.2 stages fine-tuned (30-block DiT, width 1536).

How the partial points condition it

- Global: cross-attention to 768 anchor tokens, from a frozen Utonia point backbone plus a trained 4-layer Q-Former.
- Local (main.tex line 244): the frozen SS encoder gives z_vis; it replaces the starting noise at visible cells, and the visible mask is concatenated as input channels at every step. Stage 2 gets z_vis plus a visibility flag at every step and also starts from the encoded seen latents.

Cost: 40k steps per stage on 4 L40, batch 1 per GPU. 12 sampling steps per stage, about 3 min per scene (RTX PRO 6000).

Ablation (a), Replica 4 views, CD_all / F0.05: TRELLIS* 0.288 / 0.150; global tokens only 0.105 / 0.532; local injection only 0.086 / 0.652; both 0.067 / 0.684. The local injection alone does most of it.
