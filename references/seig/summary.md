# Thinking in Blender, SEIG (2606.02580, Jun 2026)

What it does: no training, Claude Opus 4.7 in Blender. Stages: list of parts, scaffold of simple shapes, shape, material, placing, light. Each stage has a maker and a checker with a list to tick.

- The checker judges only its own stage, may look from other sides, and may undo.
- Rounds: 5 for shape, 3 material, 3 placing, 2 light. Stops when the list is ticked or the rounds run out, then takes the best try.
- Several scaffolds are tried, since a part missed there cannot be recovered later.
- NeRF synthetic: PSNR 13.58 against VIGA 11.18 to 12.33; DreamSim .302 against .362.

Broke or missing: single things, no street. No code found.

For us: the user's way of working, written as stages. The warning is that the scaffold decides everything.

Read: main text.
