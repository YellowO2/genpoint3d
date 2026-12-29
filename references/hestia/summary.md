# Hestia (2508.01014)

What it does: flies a drone camera around one thing, choosing each next view, so all of it gets seen.

- Memory is a map, not a history: 20 x 20 x 20 cells, each with 6 bits for which of its faces have been seen.
- Where to look first, then where to stand. Where to look is taught from truth, where to stand by play.
- Seen % / Chamfer cm: plain 88/20, face bits 90/17, short-sighted reward 92/13, look then stand 94/11, all 96/7 (GenNBV 92/13).
- Reward: newly seen faces, less a little for a wasted or bumping step. Looking far ahead made odd behaviour; it uses almost no look-ahead (.1).
- 256 worlds at once, 5 million steps, about 24 hours on one A6000.

Broke: thin parts, undersides. No learnt stop, 30 views.

For us: seeing all sides is learnt in a day on one GPU, when what it sees is a small map and not a picture.

Read: by a reading agent in full; the main score checked by me.
