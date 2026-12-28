# UniBRep (2610.04092)

A picture in, a true CAD solid out (flat, cylinder and free-form faces with their edges, holes kept). Code and weights promised, not out on 28 Dec 2026.

- How: TRELLIS with LoRA makes a mesh with a note on each face saying which CAD face it is part of; then split, fit and close in a CAD kernel. Denoiser, mesh in between, 3.88 min per shape.
- DeepCAD: 80.49% valid, face Chamfer .0345; CADDreamer 18.28% and .1096.
- 818 shapes: 81.30% valid, .0327; HoLa's demo 70.66% and .1028. With 31 or more faces only 37.57% valid.
- Unseen furniture (40): 72.5% valid, .0593; HoLa .1018. Real photos by eye only.

Read: method, results, limits. Nothing was run.
