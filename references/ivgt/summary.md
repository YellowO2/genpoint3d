# IVGT

Source: arXiv 2605.16258 (May 2026). Code github.com/wzzheng/IVGT (link from a search agent, not opened).

What it does

Pictures of a still scene, no cameras given, to one signed distance field that can be asked at any spot in space. VGGT's network, started from its weights, gives notes per picture; a spot is projected into each picture with the cameras the model itself predicts, the notes there are gathered, and a small network says the signed distance and colour. One pass.

Is there depth in between? Not in the surface itself, but depth is not gone: it also predicts a depth map per picture (a training loss in stage 2), and at the end uses those depth maps to find the box to search in.

Key numbers

ScanNet mesh: F 0.647, Chamfer 0.060; MonoSDF, fitted for hours per scene, 0.733, 0.042 (scene mesh table). Its table compares only with methods fitted per scene, not with Atlas, NeuralRecon or plain depth and fusion. Its own points from its depth maps beat those from its surface (pointmap text).

Not in it: separate shapes, motion, any claim on unseen backs.

For us: the 2026 form of Atlas on a geometry network's notes, for whole rooms.

Read: method, losses, mesh table, main text by search. Not read: supplement.
