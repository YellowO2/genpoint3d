# WildTrack3D

Source: arXiv 2612.12963 (Dec 2026), UW, NVIDIA, Cornell, UNC, AI2. Code, models and data "will be released"; github.com/weikaih04/wildtrack3d answers 404 (13 Dec 2026).

What it does

Promptable, online 3D tracking of any object from video: SAM 3.1 keeps each prompted object's mask and identity, a depth network gives metric depth, and a 3D head with its own memory of the object's last 8 frames predicts an oriented 3D box per frame. Several objects per video (up to 16 prompted in training). Boxes, not shapes.

Key numbers

- tab:main, 3D AUC (box 3D IoU 0.05 to 0.5): with depth, mean 37.4 on seen datasets and 49.0 on unseen, against 26.6 and 30.5 for SAM 3.1 masks lifted by depth every frame. ADT: 17.0 against depth lifting 19.5 (with depth); 10.2 against 4.5 (RGB).
- Ablation (Sec. 5, tab:ablation): the distance as a correction to the median depth inside the mask, not regressed, 30.3 against 24.6 (seen); an anchor from the 2D box instead of the mask loses 2.4.
- Its own 3D memory, not written into the tracker's: rotation-rate error 17.0 against 25.5 deg/s (supplement).
- Robot use (Sec. 6): one tracker 255 ms per step against 670 ms for per-frame detection plus point tracking.

Data (Sec. 4, supplement)

- WildTrack3D-2M: 238K videos, 2.29M tracks. SA-V pseudo-labels from SAM masks, VGGT-Omega depth and cameras, WildDet3D boxes; DROID labels by SAM 3, SAM 3D and FoundationPose (16.9K episodes).
- A Kubric set: 10 to 20 real-size objects (36K Sketchfab and TexVerse assets plus GSO), pushes, carries and drops, four camera motions, 36 frames at 6 FPS, exact boxes; "speeds capped so that the motion can be tracked at 2 FPS".

Quotes

- "Pseudo-labels are least reliable under fast motion, occlusion and unusual viewpoints" (Sec. 4)
- "a video tracker remembers the object's 2D appearance, not its geometry" (Sec. 3.1)

For our design

The same split as MoCA4D: a 2D video tracker gives each object's mask and identity every frame, and the 3D part is anchored on it (centre as a pixel offset from the mask plus a correction on the median depth in the mask). That is the standard answer to a start pose far off after a fast move. No shape, no point tracks; boxes scored at 2 FPS with speeds capped, so fast falling objects are not tested. SAM 3 + SAM 3D + FoundationPose is their label maker, not their result.

How much was read

TeX: method (Sec. 3), main table, ablation text, data section, supplement on the Kubric set and evaluation. Not read: robot and video-editing tables in detail.
