# BoxSplitGen (2602.20666, Feb 2026)

What it does: starts at one box; a classifier says which box to split, a diffusion model says the two children. ShapeNet, makes up shapes, no picture in.

- Teaching: the finest boxes of a shape are merged step by step, and the order is played backwards.
- Beats splitting a random box, token prediction and inpainting at 5 and 8 splits.
- Stop: none learnt, the user chooses the number of splits.

Code: project page only (boxsplitgen.github.io), no repo found.

For us: merging true shapes backwards gives free lessons in "which one to split, and into what".

Read: main text.
