# Modeling 3D Shapes by Reinforcement Learning (2003.12397, ECCV 2020)

What it does: the first network copying a modeller. Starts with 27 boxes everywhere, drags corners or deletes boxes for 300 steps; then a second one drags 10 loops of edges for 100 steps. One depth map as the reference.

- Reward: gain in overlap of all boxes together, .1 of overlap per box, .01 per deleted box.
- Without the reward for fewer: IoU .373 with 6.62 boxes. With: .333 with 2.06. Without overlap: .014.
- Teaching (boxes, IoU plane / guitar / car): reward only .082 / .094 / .382; copying a greedy expert on its own states .131 / .275 / .449; both .179 / .308 / .481. After the edge loops .313 / .512 (plane / guitar).
- Saying the boxes' numbers outright with reward did not learn; small moves did. Edge loops beat single corners.
- Stop: fixed number of steps.

Broke or missing: low overlap, one network per class, never adds a box. Code not checked.

For us: reward from nothing fails; a worked-out best move on its own states, then reward, works.

Read: main text.
