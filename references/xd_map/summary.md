# XD-MAP

Source: arXiv 2601.14477 (CVPR workshop 2026), TeX in source/. Read: abstract, sections 3 and 4. No code found.

Real driving. Poles and traffic lights are kept as cylinders, signs as upright planes. A mask network finds each object; all masks and points of one object over the whole drive are fitted together with Ceres, minimising the distance to the object's laser points and the distance of the rays through the mask's outline to the cylinder's edge (section 3).

Numbers: +32.3 mIoU for 3D labels over the single-shot baseline (abstract). Section 4 widens traffic lights by 5 cm and poles by 7 cm for localisation and calibration error. No pole position error is reported.

For us: the closest to our wobbly pole, one cylinder per pole fitted over all frames. It uses laser points and good poses; we would have Pi4's or ViPE's depth, which is untested.
