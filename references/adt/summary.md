# Aria Digital Twin (ADT)

Source: arXiv 2306.06362, projectaria.com/datasets/adt

What it does

Real indoor sequences with a moving Aria camera, true camera, rendered depth and masks, and mocap object poses. Our standard real test, through the TAPVid-3D clips.

Details, copied from the old README

## Aria Digital Twin, ADT (checked 7 Dec 2026)

Read as web pages through a summariser (so quotes are secondhand): the ADT paper HTML (arXiv 2306.06362, Sections 3.1 to 3.4), the projectaria.com ADT page and licence page, the projectaria_tools docs pages Data Format, Object Models, Dataset Download, and TAPVid-3D's README, generate_adt.py, adt_utils.py, adt_v1v2_mappings.py, tapvid3d_splits.py (raw GitHub, read in full by grep and sed). The data itself was not downloaded.

Has:
- Size: "200 sequences (about 400 minutes), 398 objects (324 stationary, 74 dynamic), 2 real indoor scenes" (project page). The docs page says 236 sequences and the paper says 200; the docs also list 284 apartment and 52 office sequences, which do not add up, so the count is unclear.
- Object poses: OptiTrack motion capture, rigid marker bodies, "high rate sub-millimeter level precision poses" (paper Section 3.2); no rate in Hz given. scene_objects.csv: 6DoF object-to-world, timestamp -1 means static (Data Format).
- Meshes: ATOS 5 Bluelight laser scan for geometry, photogrammetry for materials; dynamic objects scanned with and without markers (Sections 3.1, 3.2). Layout alignment error 4.67 mm (P50), 20.51 mm (P80). Delivered as one GLB per object (3d-asset.glb, CC_BY-SA.txt, metadata.json), about 5.5 GB for all (Object Models page). DinoToy was removed from the download for legal reasons.
- Camera: aria_trajectory.csv, 6DoF from the ground-truth system. Rotation error 1.29 degrees, translation error 6.83 mm (Table 1).
- Depth and masks: rendered from the digital twin, "integers expressing the depth in the camera's Z-axis, in units of mm", instance id per pixel (Data Format, depth_images.vrs, segmentations.vrs). Also 2D and 3D boxes, instances.json (motion type, rigidity), eye gaze at 30 Hz. Images 30 fps.
- Human: skeleton joints and raw markers from the Biomechanic57 template, body mesh from proprietary software (Section 3.2). Only in sequences with a bodysuit (Skeleton_*.json, skeleton_aria_association.json).

Missing:
- No mass, friction, bounciness or material physics: none of these words appear on the Data Format or Object Models pages, nor in the paper sections read.
- No contacts or grasp labels. No hand pose: "hand" does not appear in the Data Format page, and the paper does not mention hand tracking (the body skeleton may not give fingers).
- Scenes are two rooms, so the room itself (walls, floor) is a scanned layout, not a physics description.

Access:
- Sign-up is an email on projectaria.com/datasets/adt, "ACCESS THE DATASETS", which gives a CDN json of download links that "will expire in 14 days" (Dataset Download). The agreement is the "Sequence Data License Agreement" (non-commercial research use, per the licence page); object models are CC BY-SA.
- Size: "ADT data without MPS is approximately 3.5TB"; the sample sequence is about 500 MB. Data types are numbered 0 to 9 (0 is the VRS video, 6 the main ground truth) and can be fetched per sequence with aria_dataset_downloader. Our notes say the downloader does not retry and some files break (machines skill).

TAPVid-3D clips to ADT (adt_utils.py, generate_adt.py):
- A clip name is <sequence>_<chunk>, e.g. Apartment_release_clean_seq140_3. adt_v1v2_mappings.py maps the sequence to the real folder, "Apartment_release_clean_seq140" to "Apartment_release_clean_seq140_M1292", Lite ones to "..._61283".
- Frames: N_FRAMES = 300; the chunk is timestamps_ns[chunk*300 : (chunk+1)*300] of the RGB stream "214-1" (device 0), after dropping timestamps outside the ground truth's start and end. So the clip is frames 300*chunk to 300*chunk+299 of the 30 fps RGB stream, 10 s. Rendered at 512 x 512, focal 280 (constants in adt_utils.py).
- The real names of our 12 clips are the ones in genpoint3d/harness/splits/adt.txt, so the original sequences are fully identified; the same 12 are in tapvid3d_splits.py MINIVAL_FILES.
- The generator downloads only the main_vrs, main_groundtruth, segmentation and depth files (README: "-d 0 6 7 8"), so the camera, depth, masks, object poses and the skeleton in main_groundtruth are all there for the same frames.

For our design

No mass, friction or hand pose, so it scores points and hidden points, not physics values. See docs/design.md for the test.

How much was read

Web pages through a summariser (7 Dec 2026), listed in the text. The data itself was not downloaded.
