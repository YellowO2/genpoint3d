# SOV-CAD (2607.04119)

What it does: three pictures of a part to CAD steps, looking at its own render after every step.

- Each turn: one of 12 commands and up to 20 amounts, each amount one of 256 steps, from two heads.
- 65M weights and a frozen ViT-B/32; 39,430 recorded builds, 30 passes, one A6000 (hours not said). No play.
- Chamfer x100 / IoU / broken: all .23/.85/9.7%; without looking at its render .31/.83/3.5%; one view .50/.81/17.6%; told no reward .25/.84/5.1%.
- Stops with an end command.

Code: github.com/LukePhong/SOV-CAD (not checked).

For us: a small network on one GPU can do kind plus amounts in steps, and looking at its own render helps.

Read: by a reading agent in full; the ablations checked by me.
