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

From the code (13 Dec 2026)

- Iterations (cotracker3_offline.py forward, cotracker3_online.py forward_window): 4 iterations in training (train_on_kubric.py --train_iters 4). coords detached at the start of each iteration, update added: coords = coords + delta; vis and confidence logits also accumulate. Online: windows of 16 step 8, previous window overlap copied in, detached per iteration.
- Features: BasicEncoder (blocks.py) at stride 4, 128 ch, instance norm, on the full frame (384x512 model_resolution), L2-normalised, 4-level avg-pool pyramid. Each point's query feature is sampled once at the query frame in a (2r+1)^2 support, r = corr_radius 3 (7x7); at every iteration the current position's 7x7 patch of features is correlated with that support per level, giving a 7x7x7x7 volume, then an MLP (corr_mlp) per level.
- Positional encodings: Fourier posenc (embeddings.py) of relative coords forward and backward, degrees 0 to 10 (offline); 1D sin/cos time embedding interpolated to the window length; updateformer: hidden 384, space 3 and time 3 layers, 64 virtual tracks.
- Loss (losses.py, train_on_kubric.py): sequence_loss over iterations, gamma 0.8; Huber with delta 6 on visible points (--add_huber_loss) else L1; visible weight 0.05, invisible weight 0.01 (L1); visibility BCE weight 1; confidence BCE (is the point within 12 px) weight 1.
- Training: offline sequence_len 60, 512 tracks, one window of the whole clip; online sequence_len 64, window 16, 384 tracks; batch 1 per GPU on 32 GPUs; AdamW lr 5e-4, wd 5e-4, OneCycleLR cos with pct_start 0.05, num_steps + 100; grad clip 1.0; mixed precision. Gradient does not pass between windows (detach each iteration).

How much was read: cotracker3_offline.py, cotracker3_online.py, losses.py, train_on_kubric.py, launch scripts, blocks.py (encoder head).

For us, training settings: the LR schedule and EMA here are for the final run only; the design-stage runs keep a constant LR (README, "Which training settings ... belong to which runs").

Cost of the look (code read 15 Dec 2026, cotracker3_online.py forward_window l.184-205, get_correlation_feat l.130): every iteration re-samples the 128-channel feature map at each track's 7x7 support per level (bilinear_sampler over all B*T frames and all N tracks in one call, no loop over tracks), then einsum against the query support. Fine for sparse tracks (384 tracks, window 16); nothing is cached across iterations.
