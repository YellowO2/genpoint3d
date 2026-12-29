# Diffusion on Syntax Trees (2405.20519, NeurIPS 2024)

What it does: a small network looks at a target picture, its own drawing and its own list of shapes, and says one edit. Again and again until they match. 2D only.

- Sees each turn: target picture, render of what it has now, the list as it is now. No history.
- One edit: first where (a token that points into the list), then what goes there. Anything not allowed is masked out. An edit holds fewer than two shapes. Adding and dropping are the same move: swap a small piece for a bigger or smaller one.
- Lessons, with no reward at all: take a true list, spoil it 1 to 5 times, teach the first step of the shortest way back. That beats teaching it to undo the last spoil (fewer steps needed). Best when 1 in 5 lessons starts from a wholly random other list (figure only).
- Taking away the render of what it has now "drastically hindered" it (figure only).
- A second network looks at the two pictures and guesses how many edits are left, taught from the true count. Used only to pick which tries to go on with, never as a reward.
- Machine: 3 days on one A6000, endless made-up pictures.

Broke or missing: no learnt stop (it ends when the pictures match, or the budget is out); needs true lists; only flat drawings.

Code: linked from tree-diffusion.github.io (not checked).

For us: the nearest recipe with known truth and one GPU.

Read: main text.
