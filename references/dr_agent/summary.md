# Dr.Agent

Source: arXiv 2612.14084, TeX in source/. Code "will release". Read: method, tables, limits.

Agents (Claude Opus 5.5) write shape programs in Blender's Geometry Nodes; a differentiable renderer then fits the programs' numbers to mask edges and MoGe-2 normals. Six indoor scenes, three from phone video.

Numbers (table scannetpp, one office): chamfer 4.18 cm, the same agent alone in Blender 6.80, GenRecon 4.61; F at 10 cm 0.863 against GenRecon's 0.889. Without the fitting PSNR falls from 20.5 to 17.3. 8 to 12 hours and about 300M input tokens a scene.

For us: evidence that the split works, the agent picks the parts and an optimiser fits the numbers. Too slow to use.
