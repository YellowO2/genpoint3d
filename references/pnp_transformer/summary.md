# PnP-Transformer (2610.26096)

What it does: a learned solver that takes 2D-3D matches and gives the pose, compared with the classic solver on the same matches.

Key numbers (BOP, objects never trained on, same matches): EPnP with RANSAC 52.2 AR, the learned solver 41.2. The learned one loses most when many matches are wrong. Both fail on objects without texture and symmetric ones.

For us: when the matches are there, solve for the turn with geometry; do not have a network read it out. 

Read: method and main tables from the TeX. Not the code.
