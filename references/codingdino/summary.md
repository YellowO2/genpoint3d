# CodingDINO (2611.40817, Nov 2026)

What it does: Qwen3.8-27B writes a Blender, Three.js or SVG program for a target, renders it and writes it again.

- Teaching: checked teacher steps, then reward for how alike the last render is (DINO notes, and relative depth). No true program needed.
- 3DHarnessBench likeness (SigLIP2): untrained .436; with the loop .450; after recorded steps only .449; after reward .887; the teacher .872; GPT-6 Astra .941.
- The first draft without looking already has 85.4% of the quality.
- Adding depth to the reward: Betti error (holes and parts) 12.93 to 7.03; chamfer unchanged (.021 to .024).

Broke: the picture reward mends the look more than the shape.

Code: github.com/Skywalker-yqz/CodingDINO, Apache-2.0.

For us: a picture alone is a weak teacher of shape; the loop is as much a way to teach a better first draft.

Read: main text.
