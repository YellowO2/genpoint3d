LatentDreamer (2511.19512).

Writer and reader (3D ResNet VAE) over a 64^3 signed-distance grid, code of 4,096 numbers, graded on distances, a pull to a Gaussian and renders. Trained only on made-up shapes: a random number of turned blocks, randomly blurred. With ShapeNet and ModelNet, unseen kinds failed; with made-up shapes IoU "can exceed 0.90" on arbitrary shapes. Whole training within two days on one RTX 3090. How many made-up shapes: not found.

Picture side: normals from six views, one pass, graded on the writer's code and not on the surface. It is only a start: gradient descent through the reader follows (374 steps instead of 885, loss .0955 instead of .1462, 200 GSO things). End result on GSO: CD .0084, IoU .525, F .712; OpenLRM .0176, .316, .551. 70 s per thing.
