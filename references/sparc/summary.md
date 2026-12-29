# SPARC (2022, 2210.01044): lay the known shape's points on the picture, write a change to 9 numbers

What it does: a picked CAD shape gets a place, turn and size (9 numbers) from one picture. No rendering: 1,000 points of the shape are projected at the current guess, and go in with their own depth and facing, beside the picture's colour, depth and facing sampled at the same pixels. A Perceiver writes the change.

Training (supplement, "Pose sampling at train time"; main.py):
- starts far off: place 1 to 5 m in the box, size anywhere in the kind's range, turn within the right quarter for 75% and anywhere for 25%
- then the network's own next two guesses are trained on as well, "crucial", three rounds in all
- the weights take a step after every round, so no gradient passes between rounds; each round has the same loss, against the change still needed; one network

Test: 3 rounds, starting from the box middle at 3 m and the kind's middle size, the best of four turns.

Numbers (ScanNet, share placed right, Table 2):

| change | score |
|---|---|
| trained and tested with 1, 3, 5 rounds | 26.4, 31.8, 31.3 |
| shape always shown in the same standard pose, not where the guess puts it | 25.9 (easier start: the turn from ROCA) |
| only the shape's name | 21.0 (same easier start) |
| without the picture's predicted depth, facing, colour | 18.8, 20.7, 30.5 |
| all pixels in place of sparse ones | 25.0, learns the taught ones by heart faster |

Telling it which points are hidden did not help (footnote).

Limits: the shape is given, only its pose is learnt; the picture side leans on predicted depth and facing. The 1-round row is the same network, but trained for fewer updates per picture.

Read: method, training, ablation, supplement on training; main.py's loop. Not the rest.
