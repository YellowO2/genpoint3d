# MAVE

Source: arXiv 2611.22464, TeX in source/. Code: github.com/yfChang-cv/MAVE (MIT, Dec 2026). Read: method and main tables.

A film shot becomes a Blender blockout of boxes and cylinders. DA3 cameras and depth, SAM 3 masks, SAM 3D Body for people and metric scale; an agent places primitives and checks each one's depth against the observed depth.

Numbers: total score 76.1 with GPT-6.1 Sol, 72.7 with Sonnet 5.5, best plain agent 48.6 (table main_results). 1m28s to observe plus 4.6 to 13 min of agent, USD 0.054 to 0.445 a shot, 21 to 116 primitives (table efficiency). Depth order right 0.695 to 0.781; no error in metres.

For us: the quickest agent to try on our clips. Coarse, and its place error is not measured.
