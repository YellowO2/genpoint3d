# BlenderFORGE (2611.10768, NeurIPS 2026)

What it does: Qwen3-VL-8B or Qwen3.5-9B edits a Blender scene towards a target picture, up to 8 turns.

- Data: finished scenes, disturbed, so the way back is known.
- Teaching: a teacher's recorded steps (GPT-5.2) plus general questions, then reward for progress to the goal.
- Placement success at .5: untrained 1.5; steps 24.0; steps and reward 21.0; steps and general questions 25.5; all 36.0; GPT-5.2 untrained 62.8.
- Shape changes: 6 to 27.5 (GPT-5.2 39.3).

Broke or missing: it only moves things that are already there, never adds, splits or stops by itself; misjudges depth across views; loses the goal as the turns pile up.

Code: github.com/SenseTime-FVG/BlenderFORGE, MIT. Contents and weights not checked.

For us: disturbing a finished scene is a cheap way to make lessons. Recorded steps alone are weak.

Read: main text.
