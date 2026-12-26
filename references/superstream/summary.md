# SuperStream

Source: arXiv 2612.34795, TeX in source/. Code not out; its base SuperFlex is (github.com/GabrielTavernini/superflex). Read: main paper and supplement (27 Dec 2026); the training code read is SuperFlex's (references/superflex/repo).

Each object is up to 16 bendable superquadrics held in a recurrent state, updated every frame from depth, masks and cameras.

Numbers on real ADT video with true depth: IoU 0.420 with true cameras, 0.351 with LingBot-Map cameras (path error 4.7 cm), 0.07 to 0.10 above keeping points. Trained 24 h on one A100. An object needs at least 1,024 points in its first view, so small and thin ones drop out.

For us: a feed-forward net that keeps each object as a few solids over a video, on the ADT set we score on.

How it was trained (Sec Training, Loss, supplement; SuperFlex repo loss/loss.py, configs/robust)

- Three trainings, each from the previous weights: SuperDec (points to superquadrics), SuperFlex (ShapeNet, no shape labels, 1000 epochs), then SuperStream.
- Target: the shapes a frozen SuperFlex gives on the complete object. The student sees partial views and must output those shapes. SuperFlex's robust training keeps only teacher fits with IoU 0.8 or more.
- Loss: Hungarian matching; existence; Chamfer between surface points of the matched shapes, not on size, turn or place numbers; a second Chamfer with the true place put in, "isolating shape, scale, and rotation errors"; IoU with the complete object.
- Frame: the object's first view is centred and scaled to a unit cube, and the same shift and scale are kept for all later views and the target.
- Time: 16 tokens, the state after one view starts the next; 1 to 100 views per sample, stride 1 to 30; loss on the last view only, gradients through the last 5. Learned per-channel gate, ASE IoU 0.629 against 0.516 with none.
- Data: 27,808 ShapeNet objects with 24 views and 4,488 ASE objects seen in scenes, half and half. ADT IoU with LingBot-Map cameras by ShapeNet/ASE share: 100/0 0.251, 86/14 0.339, 50/50 0.351, 0/100 0.348.
- Turns of up to 180 degrees about the vertical and 7.5 of tilt. 100k steps, batch 16, Adam one-cycle peak 1e-4, clip 1.

Not in it: moving objects (over 1 cm dropped), finding the objects (masks given), images (points in).
