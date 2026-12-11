# Visual SLAM: why filter?

Source: Strasdat, Montiel, Davison, Image and Vision Computing 2012

What it does

Compares keyframe bundle adjustment with filtering, by accuracy against cost.

Details, copied from the old README

- Strasdat, Montiel, Davison, "Visual SLAM: why filter?" (Image and Vision Computing 2012, preprint). Monte Carlo runs, stereo and monocular, accuracy by entropy reduction and RMSE against cost. Abstract: "keyframe bundle adjustment outperforms filtering, since it gives the most accuracy per unit of computing time". Conclusion: "it is usually more profitable to increase the number of features than the number of frames". Section 6: in the hardest monocular setting (low parallax, low overlap) "BA outperforms filtering by magnitudes, but increasing M helps the filter". It names the sliding window of Sibley et al. as BA for local motion, and says incremental BA (iSAM2) may cost less than batch BA for large maps, with no clear accuracy gain for local SLAM. Filters marginalise old poses; a joint Gaussian over all variables scales badly. It assumes known data association.

- Fixed-lag and iSAM2 (search snippets only): Forster et al. (arXiv 1512.02363) say filters are fast but lose accuracy to linearisation error, full smoothing is accurate but costly, and "it is not clear how to set the length of the estimation window". A VIO survey (arXiv 1906.03289): fixed-lag smoothers beat filters on accuracy but still suffer inconsistency from marginalisation. Huai et al. (arXiv 2102.08596), simulation NEES for pose, ideal 6: incremental fixed-lag 657, batch fixed-lag 800, iSAM2 9.3, their right-invariant fixed-lag 6.6.

For our design

Bears on the open question in docs/design.md: streaming or the whole video.

How much was read

PDF text, abstract and Sections 6 to 8 by search (5 Dec 2026).
