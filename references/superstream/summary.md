# SuperStream

Source: arXiv 2612.34795, TeX in source/. Code not out; its base SuperFlex is (github.com/GabrielTavernini/superflex). Read: method, main tables, limits.

Each object is up to 16 bendable superquadrics held in a recurrent state, updated every frame from depth, masks and cameras.

Numbers on real ADT video with true depth: IoU 0.420 with true cameras, 0.351 with LingBot-Map cameras (path error 4.7 cm), 0.07 to 0.10 above keeping points. Trained 24 h on one A100. An object needs at least 1,024 points in its first view, so small and thin ones drop out.

For us: a feed-forward net that keeps each object as a few solids over a video, on the ADT set we score on.
