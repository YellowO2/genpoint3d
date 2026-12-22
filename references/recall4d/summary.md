# Recall4D

Source: arXiv 2611.33655 (25 Nov 2026), CVPR style. Project page kincin.github.io/Recall4D; code not checked.

What it does

A training-free wrapper for window-chained feed-forward 4D trackers (Point4D and five others). It finds that long-video error is not window registration drift but forgetting: points that leave the view are re-predicted from windows that never see them. Static points (outside SAM 3.1 masks in frame 1) keep one world position, refined by a running mean of decodes at 4 keyframes per window while in view, held while out of view. Moving objects get up to 32 anchors each, decoded, and every other point follows its 6 nearest anchors by skinning.

Key numbers

- PointOdyssey val, 1,000 frames (tab1): true inter-window transforms change EPE 1.569 to 1.568; only holding unseen points 1.168 (-26%), with true visibility 1.043 (-33%); Recall4D 0.889 (-43%). Static out-of-frame EPE 1.799 to 0.433; dynamic out-of-frame 1.856 to 1.534.
- Long videos: Point4D EPE down 12 to 14%, SR doubled at 2,000 frames, 7.6x faster (sec 6.1, tab3). Five other backbones: EPE down 10 to 23% (tab6).
- Skinning from anchors beats dense decoding under the same split, EPE 0.889 against 0.916, at a quarter of the time (tab5). False "moving" labels hurt more than misses.

Quotes

- "it keeps re-predicting what it should have remembered" (sec 3)
- "Static points should therefore be stored and refined" (sec 3)

For our design

- Independent evidence for bodies over per-point re-prediction: one static body that keeps its geometry, and a few anchors per moving thing (our rigid pose per body is the extreme case) beat decoding every point every frame, in error and speed.
- Their static points are still as wrong as moving ones while visible (1.25 against 1.19) when re-decoded each window; averaging fixes it. Supports fusing the static scene once rather than per frame.
- Hidden moving points barely gain from holding (9 to 15%): what carries them is motion, which is our physics step.

Read: analysis, method (persistent state), setup, results, tab1. Not read: anchor details (sec 4.3), supplement.
