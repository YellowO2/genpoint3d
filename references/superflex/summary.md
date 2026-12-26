# SuperFlex (2607.01015, ECCV 2026)

A trained network: points of one object in, up to 16 superquadrics with taper and bend out, 0.008 s. The best learned one with code and checkpoints (26 Dec 2026). Starts from SuperDec's weights (configs/train.yaml:11), not from scratch.

Training loss, repo/superflex/loss/loss.py; weights, configs/train.yaml:88-99:
- IoU, 0.2 (335-354): at points in the unit cube, inside chance per shape = sigmoid(-sdf / 0.001) times exist; union of all shapes; minus log IoU against the true inside or outside. This is what makes them solid.
- surface, 0.2 times 16 (298-318): each surface point's distance to every shape, cut off at 0.05, 0.1 of it when the point is inside the shape, weighted by the assignment, not by exist.
- overlap, 5.0 (356-364): points deeper than 0.05 inside more than one shape that exists.
- fewer, 1.26 (248-252) and exist, 0.02 (241-246; the paper says 0.01): the same as SuperDec. Kept at test when exist > 0.5.
- box, 0 (off).

Start: queries zeros plus a position code (superflex/superflex.py:37); bend starts near zero (models/heads.py:24-33).
Data: ShapeNet, 13 classes, 4096 surface points with normals, inside labels from points.npz (dataloader.py:335-356); 1000 epochs, batch 32, lr 3e-4, 4 GPUs.
Partial points (configs/robust/train.yaml, loss.py:10-224): points hidden on purpose, and trained by matching to shapes fitted beforehand (kept when IoU is at least 0.8), then 100 epochs on ASE.

Numbers:
- ShapeNet (tab:main): IoU 0.72 with 5.64 shapes; SuperDec 0.59 with 5.79; Marching Primitives, a fit, 0.56 with 24.1.
- After 1000 steps of fitting, 5 s (tab:opti): 0.87.
- Partial ASE objects (tab:occlusion): 0.20 plain, 0.48 trained with hidden points, 0.54 with ASE added.
- Loss parts (loss-ablation): surface distance only 0.59; IoU loss alone 0.74 but 32% overlap; plus surface 0.72, 14%; plus overlap 0.72, 8%.
- Measured by others (2607.05568): 66.8% HumanPrim, 67.6% Toys4K, 63.3% ShapeNet.

Limits: single objects from points, no video. Misses thin parts, recall 0.44 (superdyn/). Nobody compares it with SuperFit directly. The IoU loss is so sharp (0.001) that it pulls only near a shape's surface, so the warm start probably matters (our reading; the paper gives no from-scratch result).
Read: method, tables, appendix in part; both losses, decoder, heads, configs, data loader. Nothing was run.
