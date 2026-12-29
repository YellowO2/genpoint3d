# CADReasoner (2026, 2603.29847): a language model rewrites a CAD program after seeing it rendered

Input is a given 3D shape or scan, not a photo.

- One model (Qwen2-VL 2B) for all rounds. It sees the target, the last program and its render.
- Taught on its own guesses made on shapes it was not taught on: the data is split 1:3:9; the first part teaches the first guess, then guesses are made on the second part to teach round 2, and on the third to teach round 3. Rounds are mixed evenly.
- Reason given: a first guess that is nearly perfect on the taught shapes leaves "little signal to learn refinement". They do not test it without the split.
- No gradient between rounds (each is a separate example, target always the true program).

Overlap (IoU), points in, greedy, 1 to 5 rounds: DeepCAD 86.1 to 89.2, Fusion360 77.3 to 83.1, MCB 41.3 to 49.1. The best round so far is picked with the given shape, so it can never get worse; that choice needs the true input shape.

Read: training, choosing, main tables. Not the rest.
