"""The constants that set the units the model sees."""

# A typical clip's unit, in metres: Kubric's typical scene distance (the
# median per clip is 8.9 m on our clips, 9.3 m on the old Kubric), the sizes
# the model knows. Each clip's own unit scales it by the clip's frame-0
# spread against a typical one (MATCH_SPREAD; `ClipDataset._clip_unit`), from
# frame 0 alone so nothing of a forecast frame leaks into it: a 3 m scene and
# a street look the size the model knows, and tracking is the same at any scale.
SCENE_SCALE = 9.0
# A typical Kubric frame's spread of cell positions in model units (the median
# over clips is 0.37 on our clips, 0.33 on the old Kubric): each clip's own
# frame-0 spread is this in its unit, and the matcher brings it to 1.
MATCH_SPREAD = 0.35
# Gravity, which a clip's own unit does not keep one number: told to the
# model per clip, down, in the clip's unit per frame squared, over a typical
# clip's, so a typical clip's is 1.
GRAVITY = 9.81            # m / s^2
MOVI_FPS = 12             # MOVi's 24 frames in 2 s: the reference clip's, and any clip's that does not store its own
GRAVITY_REF = GRAVITY / MOVI_FPS ** 2 / SCENE_SCALE
# Inputs further than this from the camera (metres) are held at it: beyond
# Kubric's background (tracked points to 51 m), so it cuts only real video's sky.
RADIUS = 60.0
# Points are tracked only within this distance of the camera at their query
# frame (metres): Kubric's sky is the inside of a dome 40 m out with a photo
# on it, a surface real video does not have, and nothing else is that far.
REACH = 30.0

# What each point's displacement from its anchor is divided by to make the
# target (`ClipDataset`), measured on 200 Kubric clips.
TRAJ_SCALE_DISP = 0.0992
