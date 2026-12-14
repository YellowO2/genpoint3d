# BundleTrack (IROS 2021, 2108.00516)

Code read: repo/src/Bundler.cpp, config_ycbineoat.yml (15 Dec 2026). The front end that BundleSDF grew from.

Keyframes:
- frame 0 always; a failed frame never
- new keyframe when the object rotation (full geodesic distance between pose_in_model rotations) is at least min_rot = 10 deg from every keyframe; min_feat_num = 0; no visibility check
- bundle adjustment: all keyframes if they fit in max_BA_frames = 15, else keyframe 0 plus greedily the keyframe with the smallest summed rotation to those chosen (greedy_rot)
- pool: keyframes never dropped; the last window_size + 3 = 5 frames kept
