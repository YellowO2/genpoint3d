# Compositionally generalizable 3D structure prediction (2012.02493)

One picture of one object to its 3D parts, trained on PartNet chairs only, tested on other kinds. Each part's shape is read locally and its place is given relative to its neighbours.

Error (EMD, lower is better):

| | chair (seen) | table | cabinet | bed |
| --- | --- | --- | --- | --- |
| whole shape, encoder-decoder | 0.026 | 0.091 | 0.095 | 0.057 |
| theirs, parts | 0.028 | 0.054 | 0.060 | 0.042 |
| GCN given the true part masks | 0.026 | 0.073 | 0.080 | 0.053 |
| theirs, in that setting | 0.017 | 0.048 | 0.053 | 0.033 |

Place relative to a neighbour against absolute, L1: chair 0.023 against 0.035, table 0.038 against 0.080.

Their own words: "explicit part inputs can not guarantee the compositional generalizability".

For us: parts carry over to unseen kinds better than wholes, but only when the network looks at each part locally. Synthetic single objects, clean background, old networks.

Read: method, experiments, tables.
