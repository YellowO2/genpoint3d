# HPN, learning by locality (Bechtold, Tatarchenko, Fischer, Brox, CVPR 2021)

Source: https://arxiv.org/abs/2104.00476

One true depth picture of a shape to its whole surface. The usual network squeezes the whole picture into one code (ONet). Theirs answers for small patches of the picture (16 to 256 pixels) and averages the answers.

The closest match to our finding: with perfect seen depth given, the one-code network still misses the seen side of new kinds.

Taught on chairs, tested on all other kinds, F (table analysis_results):

| network | whole | seen side | hidden side |
|---|---|---|---|
| one code (ONet) | 23.3 | 28.6 | 22.7 |
| patches of 64 | 42.0 | 67.3 | 27.3 |
| patches of 16 | 36.6 | 57.8 | 24.5 |
| all sizes together | 42.0 | 61.7 | 30.4 |

Taught on planes, cars and chairs, taught kinds / new kinds, F (table main_results): ONet 44.4 / 29.3, LDIF 76.7 / 32.1, HPN with signed distance 54.9 / 48.2. LDIF has many local codes, but guessed from one summary of the whole picture. Two shapes in one picture: ONet 18.3, HPN with signed distance 42.4.

Amount of training data, new kinds, F (figure lessdata):

| share of the data | 0.01% | 0.1% | 1% | 10% | 50% | 100% |
|---|---|---|---|---|---|---|
| patches of 64 | 17.0 | 26.7 | 42.7 | 42.3 | 42.3 | 43.2 |
| one code | 8.4 | 9.8 | 16.3 | 28.4 | 34.9 | 32.9 |

The paper does not say how many shapes 1% is.

Weak side: patches alone are noisy or wrong on hidden parts and miss legs and arm rests the one-code network gets.

For us: the lesson is reading locally. The network itself starts from depth, which we do not.

Read: the TeX, method, tables and figures' numbers.
