# BundleSDF (2303.14158), its BundleTrack front end

Code read: repo/BundleTrack/src/Bundler.cpp, Frame.h, config_ho3d.yml (15 Dec 2026). Paper not read for this.

## Training on own predictions

Nothing learned on own drift: pose graph plus feature matching.

## Keyframes (Bundler.cpp, config_ho3d.yml)

When a frame becomes a keyframe (checkAndAddKeyframe, lines 268-327):
- frame 0 always
- the frame did not fail; a failed frame is forgotten. It fails on: under 1/40 of frame 0's valid depth points; feature detection error; under min_match_with_ref = 5 matches with t-1 and with every keyframe.
- valid points at least 1/10 of frame 0's
- keypoints at least min_feat_num = 0
- rotation at least min_rot = 5 deg from every keyframe. The angle is the geodesic distance between the object's rotations (pose_in_model), ignoring rotation about the camera z axis (rotationGeodesicDistanceIgnoreRotationAroundCamZ). Translation is computed but not used (min_trans 0).
- covisibility with every keyframe at most min_visible = 1, so this check is off

Covisibility (Frame.h line 122): move frame A's object points (every 2nd pixel in the box, with depth and normal) into keyframe B's camera; the share of points whose normal is within visible_angle = 70 deg of the direction to B's camera.

Which keyframes the new frame uses:
- reference: t-1. If it has under 5 matches, keyframes are tried in order of covisibility, highest first, until one has 5.
- bundle adjustment (selectKeyFramesForBA, 436-560): all keyframes if they fit in max_BA_frames = 10, else the 10 with the highest covisibility with the new frame (normal_orientation_nearest; frame 0 not forced). Other methods in code: greedy_rot, nearest_rotations, normal_orientation_greedy.
- matched pairs: only frames within non_neighbor_max_rot = 90 deg of the new frame.

Pool: keyframes are never dropped (no erase). Non-keyframes kept in a window of window_size = 5 (oldest forgotten, lines 230-240).
