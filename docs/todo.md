# To do

The steps in order. The design is in docs/design.md, the runs in results.tsv.

| # | Step | State |
|---|---|---|
| 1 | Build the new design: stored world, engine, frame-by-frame model | Done |
| 2 | Check it runs and learns on a short run | Done: world_smoke |
| 3 | Add points as the clip goes at test | Done |
| 4 | Points as vertices: fewer points on flat things | Rule built and counted (vertices_rule_counts: 562 points a clip, not 1,361); not yet in the test-time adding |
| 5 | The whole body: every body stored whole from first sight, and corrected as more is seen | Here. Built: each body's one description (free or fixed, mass, size, colour), all its points imagined from it (the unseen side too, taught by the answer mesh), its bars, the model choosing where a point is added, the floor as a fixed body. Next: fit one clip almost perfectly (AGENTS.md), then one state loss in place of the separate parts, forecast frames the engine's alone |
| 6 | Speed: skip the matcher for asleep and out-of-frame points | After 5 |
| 7 | One proper retrain | Waits for the user's say |
| 8 | Delete the old tracker's code | After the retrain shows the new one works |
| 9 | A real physics engine in place of the stand-in | After the whole shape exists |

Later, the user's: a list of all the computing resources we have.
