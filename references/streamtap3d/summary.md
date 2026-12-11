# StreamTAP3D

Source: arXiv 2611.41415 (StreamTAP3D: Streaming 3D Point Tracking with Hybrid Memory)

What it does

Strictly causal 3D tracker with a dual memory on a fine-tuned ABot-Recon geometry model.

Key numbers (Table tab:worldcoord-tracking, WorldTrack, first 64 frames, Track4World's protocol, APD3D / AJ3D)

- StreamTAP3D: ADT 56.44 / 50.07; Dynamic Replica 59.38 / 50.72; PointOdyssey 57.63 / 40.87; PStudio 59.35 / 48.57; average 58.20 / 47.56.
- Offline, for reference: 4RC average 61.43 / 46.92; SpatialTrackerV2 57.44 / 46.46 (ADT 67.23 / 59.71); TAPIP3D 55.16 / 45.30; DELTA 53.95 / 42.80.

For our design

A causal tracker within about 3 APD of the best offline one on short clips. Not TAPVid-3D's official protocol, so not comparable with it.

How much was read

tab/tab_1.tex and grep of Section 4 (11 Dec 2026). The alignment was not read (it follows Track4World). Code: only "We will release the rendering scripts" found.
