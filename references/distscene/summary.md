# DistScene (2610.06960, Oct 2026)

One image to a scene: one TRELLIS.2 + LoRA model generates the room and all objects in one shared frame (Scene-Frame Generation), then each object is refined (Object-to-Scene Distillation). Outputs the floor and walls too. Project page only, no code or weights.

Numbers: tab:indoor_geometry on 3D-FRONT, CD-S / F-S / CD-O / F-O / IoU: DistScene 0.088 / 71.59 / 0.153 / 51.64 / 0.369; 3D-Fixer 0.130 / 65.08 / 0.170 / 48.10 / 0.353; SAM 3D 0.149 / 59.79 / 0.161 / 49.72 / 0.210; MIDI 0.155 / 53.46 / 0.216 / 36.26 / 0.164. The only table with both 3D-Fixer and SAM 3D.

For us: 3D-Fixer is second only to DistScene here, ahead of SAM 3D and MIDI on scene CD.

Read again 28 Dec 2026, method and limits: no masks, depth or layout step; the picture goes in and the room plus N things come out of one denoiser together, each in its own slot. 20 slots at test, up to 30 in training; a slot that comes out empty is dropped. So the count is the model's own.

Making the room along with the things helps the things (ablation table, before refining): thing Chamfer 0.2444 to 0.2037, F 29.98 to 40.98, box IoU 0.1798 to 0.2544.

Trained on about 125k made-up scenes (106k indoor, 18k outdoor) put together from things and empty rooms made by TRELLIS.2 itself. Limits it gives: ceilings are often missing, large outdoor scenes get holes and lose detail. One still picture, no motion.

Read: abstract, method, experiments, supplement in part.
