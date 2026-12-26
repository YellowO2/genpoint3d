# SuperDec (2504.00992, ICCV 2025)

A trained network: 4096 points of one object in, up to 16 superquadrics out, in one pass. Code and checkpoints out (repo/, f219224). SuperFlex continues it.

Training loss, superdec/loss/loss.py; weights, configs/train.yaml:83-88:
- point to shape, weight 1 (149-151): squared distance to each shape's surface, averaged by the soft point-to-shape assignment, not by exist.
- shape to point, weight 1 (153-157): averaged over shapes, weighted by exist.
- cuboid, weight 1 (100-121): each point to the face of its shape's box that its normal points to.
- fewer, weight 0.1 (168-172): (mean over shapes of sqrt(share of points + 0.01)) squared. On point shares, not on exist.
- exist, weight 0.01 (161-166): cross entropy to the detached answer "owns more than 24 points".
- No inside or volume term.

Start: queries are zeros plus a position code, so each differs (superdec/superdec.py:38, models/decoder.py:9); plain linear heads (models/heads.py:11-15).
Trained from scratch on ShapeNet, 13 classes, 1000 epochs, batch 32, lr 4e-4.
Numbers as SuperFlex measures them (its tab:main): IoU 0.59 with 5.79 shapes.

For us: a shape that is off still gets gradient, since its points pull it through the assignment.
Read: loss, heads, decoder, config; TeX in part. Nothing was run.
