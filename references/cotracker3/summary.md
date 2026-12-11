# CoTracker3

Source: arXiv 2410.11831

What it does

Point tracker with an online window and an offline full-video version.

Details, copied from the old README

- CoTracker3 (arXiv 2410.11831, Tables 1, 2), online window / offline full video, AJ and delta_avg. Kubric only: TAP-Vid DAVIS 64.5 / 76.7 vs 63.3 / 76.2; Kinetics 54.1 / 66.6 vs 53.5 / 66.5; RGB-Stacking 71.1 / 81.9 vs 74.0 / 84.9. With 15k real videos: DAVIS 63.8 / 76.3 vs 64.4 / 76.9; Kinetics 55.8 / 68.5 vs 54.7 / 67.8; RGB-Stacking 71.7 / 83.6 vs 74.3 / 85.2; mean delta_avg 76.1 vs 76.6. Dynamic Replica occluded delta 40.1 online vs 42.3 offline (visible 73.3 vs 72.2; AJ 66.4 vs 64.7). Quote: "The offline version tracks occluded points better and also improves the long-term tracking of visible points ... accessing all video frames at once helps to interpolate trajectories behind occlusions." The gap is under 1 point in most columns; the online version wins several.

For our design

Online and offline are within about 1 point, so frame by frame is not much worse.

How much was read

HTML Tables 1, 2 through a summariser (5 Dec 2026).
