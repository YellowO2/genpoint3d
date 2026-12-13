VIGIL (2611.38601). A VLM corrector with active zoom crops (up to 6x, GRPO-trained) and a confidence-gated commit, on top of SAM3.
Numbers (sec/7_experiments.tex), SA-V test / LVOS v2: SAM3 84.4 / 88.2; VIGIL 85.6 / 89.8; without zoom 84.8 / 89.7. Zoom gain is small (+0.8 / +0.1). SeCVOS overall 74.2 to 79.5; Cut-VOS 72.9 to 75.8.
Crop: the zoom is a view for the VLM to judge, not a mask refinement head. Read: method sec/4_method.tex zoom part and experiment tables.
