# Visual-to-Executable Procedural Reconstruction of Buildings (2611.03143, Nov 2026)

What it does: one facade photo to a tree of split and repeat rules, by a fine-tuned Qwen-VL-7B. It draws its draft as a flat plan, looks at it beside the photo (with SAM3 masks laid over), and writes the whole draft again.

- Teaching: supervised in two stages, first the draft, then draft plus corrections.
- Rounds 0, 1, 2: windows counted right .61, .77, .80; floors .83, .85, .86; doors .69, .78, .81; cost of mending the tree 4.32, 2.01, 1.47 (Gemini 3.1 Pro straight: 1.83).
- Stop: when draft and look agree, or after 2 rounds.
- User study: 59% prefer it, against 30%.

Broke or missing: the building's bulk is not recovered, the facade is put on a default box; only the seen front; no 3D score; no code link found.

For us: the closest learnt look-and-fix on buildings. Most of the gain is in the first round. The repeat rule (one window, said many times) is worth keeping in mind.

Read: main text. Appendix not read.
