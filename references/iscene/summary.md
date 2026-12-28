# I-Scene

Source: arXiv 2512.13683. TeX in source/. Page luling06.github.io/I-Scene-project; code not checked.

What it does

One picture and masks to a scene of separate whole things, by retraining a ready image-to-3D generator so that each thing is made while looking at the whole scene.

Key numbers (table Ablation and the training data table; F-score per thing, scene box overlap)

| | rooms like the trained ones | other scenes (26) |
|---|---|---|
| scene written in standard axes | 80.12, .860 | 63.16, .756 |
| written in the camera's axes | 81.34, .879 | 68.87, .822 |
| camera's axes, plus 15,000 random scenes | 84.28, .876 | 72.39, .857 |
| camera's axes, 25,000 random scenes only | 74.76, .778 | 70.18, .847 |

The random scenes are 2 to 12 Objaverse things thrown together with random turns, not touching.

For us

- The frame hardly matters on scenes like the trained ones and matters a lot on others.
- Random piles of varied things carry over better than 25,000 proper rooms. Our Kubric scenes are of that sort; the variety of things is what is left to raise.
- It starts from a generator already trained on very many things, so it says little about learning shapes from few.

Not usable as it is: masks given, a generator of 15.5 s a thing.

Read: experiments, method and appendix in part.
