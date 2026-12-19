CenterPoint tracking (2006.11275): detection runs over the whole scene each frame; the head predicts a velocity per object; tracking is greedy closest-centre matching after back-projecting.

Answers
- Where it looks: nowhere special, the detector sees the full scene. Each detection centre is moved by the negative velocity times the time lag (repo/pub_tracker.py: ct + velocity * -1 * time_lag), then matched to the previous track centre.
- Jump: per-class distance gate, NUSCENE_CLS_VELOCITY_ERROR = car 4, truck 4, bus 5.5, trailer 3, pedestrian 1, motorcycle 13, bicycle 3 m (99.9 percentile of velocity error per 0.5 s, code comment). Cost is centre L2, greedy (Hungarian optional).
- Re-found: unmatched tracks live while age < max_age (pub_test.py default max_age=3, in repo as downloaded), continuing by their own velocity. Class must match.
- Measured: learned velocity with back-projection +3.7 AMOTA over a Mahalanobis Kalman filter on the same detections (track_ablation); 63.8 vs 15.1 AMOTA over AB3D on test.

Read: tracking section, tables, supplement algorithm, pub_tracker.py, pub_test.py (grep). Not verified: the exact max_age used for the leaderboard run.
