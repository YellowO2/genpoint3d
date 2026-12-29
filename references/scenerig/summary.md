# SceneRig

Source: arXiv 2610.28585, TeX in source/. Read: method, ablations, appendix on settling and the Move tool.

One photo to a scene that plays. Things are stood on their support one by one, support first, dropped from 2 mm, then fitted sideways, in yaw and in size (the height is left to the drop), then dropped again; a failed fit goes back. Then an agent picks a thing and one of six moves (x, y, both, size, yaw, flip). It does not say how far: Move tries .05, .15 and .4 of the thing's size each way (yaw 5, 15, 40 degrees; size .8, .9, 1.1, 1.25), then finer. Each try is first stood on what is below. Kept only if the outline score gains .01 and it stays stable.

Numbers (table placement-ablation, table replay-placement-ablation): Move 20/25 replays, agent saying amounts 11/25; FG-IoU .819 and .792; F1@10 .93 and .92. Raw SAM3D .705, settled all at once .664. 25 replays is few.

Limits: tabletops; rooms are still hard.
