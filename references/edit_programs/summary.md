# Learning to Edit Visual Programs (2406.02383, NeurIPS 2024)

What it does: one network writes a draft in one go; a second sees the draft, its picture and the target, and says one local edit (7 kinds, with add, remove and change), where, and its numbers.

- Teaching: the right edit is worked out between the network's own wrong draft and the truth (findEdits). Own drafts beat made-up damage.
- One go against with edits: layout cIoU .94 to .98; 2D shapes chamfer .156 to .111; 3D shapes IoU 83.3 to 85.3.
- A local edit beats writing the whole program again.
- Stop: a search keeps the best by measured score, about 60 s a 3D shape. No learnt stop.

Broke or missing: single shapes, voxels in, not pictures.

Code: github.com/rkjones4/VPI-Edit.

For us: the cleanest recipe for teaching add and drop. It needs the true shapes, which Kubric gives.

Read: main text.
