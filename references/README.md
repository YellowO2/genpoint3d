# References

Papers we compare with or take ideas from. Each with code has a folder here; `repo/` inside it is a git clone, and `paper.txt` the paper's text, both gitignored.

## 3D point tracking

| | paper | code | why it is on the list |
| --- | --- | --- | --- |
| TAPIP3D | arXiv 2504.14717 | `zbw001/TAPIP3D` | Our Kubric data and our metric both come from it. |
| DELTA | arXiv 2410.24211, ICLR 2025 | `snap-research/DELTA_densetrack3d` | The baseline the newest papers compare against most. Source of the Kubric3D numbers. |
| SpatialTrackerV2 | arXiv 2507.12462 | `henry123-boy/SpaTrackerV2` | Current best on TAPVid-3D. Tracks and estimates depth in one model. |
| 4RC | arXiv 2602.10094 | `Luo-Yihang/4RC` | Yihang's. 4D reconstruction from RGB only, where this project wants to end up. |

How these were chosen (9 Oct 2026): the two newest 3D tracking papers we found (arXiv 2609.34035 and 2605.12587) both compare against DELTA, TAPIP3D and SpatialTrackerV2. The 4D reconstruction papers (4RC, D4RT, SM4RT) compare against each other instead. Trackers are given depth and camera, reconstruction models estimate them; we are given both, so the trackers match our setup.

### What we have read out of them

TAPIP3D (`tapip3d/repo`)
- Picks which points to track as CoTracker does: any point visible in the first or the middle frame (`configs/dataset/train/kubric_base.yaml`, `traj_mode`). No preference for moving points.
- Scores with the global median rescale, and with intrinsics resized so the short side is 256 px (`evaluation/metrics.py`). The pixel thresholds are defined at that size.
- Trains at 384x512 on 384 tracks per clip, with flips, crops, blur and colour jitter.

DELTA (`delta/repo`)
- Kubric3D, 143 test videos of 24 frames, a query on every pixel: AJ 81.4, APD3D 88.6. Dense queries, so not like-for-like with sparse ones.
- Predicts depth as `log(d_t / d_1)`.

SpatialTrackerV2 (`spatialtrackerv2/repo`, `models/SpaTrackV2/models/tracker3D/TrackRefiner.py`)
- Each refinement round carries, besides the tracks: visibility, a confidence and a dynamic probability per point (static or moving), each fed back and corrected; a depth scale and shift per frame and a dense depth residual (depth is refined, not given).
- Each round fits the camera to the points it believes static, weighted by the dynamic probability and confidence (`cam_from_track`): a rigid fit inside the loop.
- Per-point tokens are rebuilt each round from the carried state; a few global tokens are carried round to round.

4RC: cloned, not read yet.

## What good looks like

Kubric3D is the right comparison: same simulator, 24 frames, RGB-D with true depth (DELTA, Table 3). APD3D is our APD.

| method | AJ | APD3D | OA |
| --- | --- | --- | --- |
| DELTA | 81.4 | 88.6 | 96.6 |
| DOT-3D | 72.3 | 77.5 | 88.7 |
| SpatialTracker | 42.7 | 51.6 | 96.5 |

DELTA trains on 5,632 Kubric videos; we have 3,144 train clips.

TAPVid-3D, real video with estimated depth (TAPIP3D, Table 1), far harder: TAPIP3D AJ3D 18.8 / APD3D 27.4, DELTA 17.8 / 26.3, CoTracker3 + M-SaM 17.3 / 25.9.

4D reconstruction on Kubric (dense, Sim(3)-aligned, so it favours them): 4RC APD 85.44, V-DPM 71.12, TraceAnything 59.98, St4RTrack 50.65. Use it for the scale of the number, not the gap. sota2.com reports 4RC at 55.38; don't cite it.

The metric (TAPIP3D `evaluation/tapvid3d_metrics.py`, ours in `genpoint3d/train/tools/metrics.py`): the share of points within 1, 2, 4, 8, 16 px thresholds back-projected into 3D by depth (a far point gets a larger tolerance), averaged: APD3D. AJ3D also needs visibility right, so APD is always at or above AJ. Scored after a global median rescale, as TAPIP3D does.

## 3D forecasting

None reports per-point 3D forecasts on physics scenes like Kubric (checked 24 Oct 2026).

- MolmoMotion (arXiv 2606.18558, `allenai/molmo-motion`): 3D trajectories in a metric world frame, from a text instruction, 3 history frames and 8 points a call; 4B parameters. PointMotionBench, 2 s at 15 fps: HOT3D ADE 0.109 m, WorldTrack 0.143 m. Running it on our clips stopped on a PyTorch build newer than NSCC's driver.
- MotionForesight (arXiv 2607.16192): one RGB video plus estimated depth, 15 frames ahead, a LoRA on the Wan 2.1 video model. SSv2: ADE 4.47 cm. Code not out when checked.
- Point4Cast (CVPR 2026, MERL): streaming video to 3D point maps and cameras for past, present and future; surfaces, no point identity. Trained on Kubric, PointOdyssey, Stereo4D. merl.com/publications/docs/TR2026-077.pdf
- RigidFormer (arXiv 2605.09196): learned rigid dynamics from object point clouds on Kubric MOVi-A/B; starts from the full true state, not video. FIGNet and HopNet are its mesh-based predecessors.
- Video-Point Model / VP-WorldBench (arXiv 2610.28594): posed cameras plus text, forecasts video and 3D tracks; APD 50.05 on simulated robot clips, 64 frames forecast.

The camera is an input in all of them, as for us; only the 4D reconstruction models (D4RT, 4RC) estimate it.

## 2D, for the idea only

- Gen-points, Generative Point Tracking and Forecasting (Lu, Cao, Feng, Owens, CVPR 2026): tracking and forecasting as one generative task, in 2D pixels. Code still empty when checked (Charles-Lu/Generative-Point-Tracking-and-Forecasting). Text in `gen-points/paper.txt`.
- genpt (arXiv 2510.20951, `tesfaldet/genpt`): the same idea with full code; its design is CoTracker3's.
- What Happens Next? (Boduljak et al., ICLR 2026, arXiv 2509.21592): 2D trajectory forecasting.

## Physics with networks

- Learning to Simulate Complex Physics with Graph Networks (Sanchez-Gonzalez et al., ICML 2020, arXiv 2002.09405): the next state of particles from their neighbours. Needs the true particles, no video. The idea we take: a point's future follows its body's.

The closest physics-from-video work is in the Later list of docs/design.md (VideoPhysEdit, OVOW, ReconPhys, MatPhys, PhysGM).

## Guess, play, correct (checked 4 Dec 2026)

No 2026 work found corrects both what a body is and what it does now, every frame, with one trained model and a real engine. Most correct by a change: the engine's guess plus a trust times the gap to what is seen.

- WeatherDreamer (arXiv 2611.18393): a weather forecast played forward, corrected by new readings with a learned trust; with no readings it keeps the forecast. Its learned trusts came out too low for some inputs.
- HLOBA (arXiv 2603.04395): the same change, its trust worked out from how unsure the forecast and the reading are.
- Kandukuri et al. (3DV 2024, arXiv 2309.15703): a Kalman filter with a differentiable physics engine; corrects pose, speed, spin and friction each frame, fitted per video.
- Physically Embodied Gaussian Splatting (CoRL 2024, arXiv 2406.10788): corrects by pushes from the image into the engine, tuned by hand per scene.

## What is at the back

None found imagines the never-seen back of objects through a whole video.

- Complet4R (CVPR 2026, arXiv 2603.27300): from VGGT, the full geometry at every frame, parts hidden now but seen in other frames included, not parts never seen; scored by APD on 3D tracking, 64 frames under 3 s. The closest scored rival. Code promised.
- SAM 3D Objects (arXiv 2511.16624): one image and a mask to an object's full shape and pose, built for cluttered, partly hidden objects; about 20 s and 20 GB an object. A TRELLIS-style inner code that could be a layer in ours.
- ShapeR (CVPR 2026, arXiv 2601.11514): several posed frames, sparse 3D points and a mask to a metric shape; its inputs are what our model holds.
- arXiv 2604.12309 (CVPR 2026): a 3D generator's inner code fed into a video model beats feeding its final shape.
- RigidBench (arXiv 2608.15555, `swarnim-j/RigidBench`): photo-real Blender scenes with Bullet physics, 5,000 clips of 49 frames; per object pose, speed, contacts, mass, friction, bounciness. Its point tracks drop hidden points; the meshes would give them. The data to add after Kubric.

### Shape priors to try as a layer (checked 4 Dec 2026)

No one has measured any of these on objects as small as Kubric's (20-60 px), nor whether frozen image or video features hold an object's back at all; we test it ourselves, scoring only each object's never-seen side against its true mesh, against the seen points mirrored through the centre.

- ShapeR (`facebookresearch/ShapeR`, CC BY-NC): posed frames, sparse 3D points and masks in, our model's own inputs; trained with low resolution and occlusion; about 1.5B. Its training meshes may include GSO.
- TripoSG VAE (`VAST-AI-Research/TripoSG`, MIT): points in, a set of 2048 x 64 codes out, a distance-to-surface decoder; fits 8 GB. The cheapest points-in layer.
- Hunyuan3D 2.1 VAE and Omni (`Tencent-Hunyuan/Hunyuan3D-2.1`, Tencent licence): points in, with training code; Omni also takes partial points.
- SAM 3D Objects shape stage (gated, SAM Licence allows fine-tuning): crop, mask and image in, a 16^3 x 8 code, 1 or 4 steps distilled, about 3.4 GB in bf16; its encoder takes a 64^3 grid, not points. Flat backs reported when the back is unseen.
- TRELLIS / Amodal3R (MIT / CC BY): the only results on hidden GSO objects; images in, not points.
- Frozen backbones: WAN 2.1 video features held the most 3D in probes (visible surfaces only); VGGT-style geometry features beat DINOv2 for filling hidden surfaces (VolFill, arXiv 2605.31466). Hints say a small head on frozen features will not reach the back without tuning.
- TripoSR: tested (runs.md, triposr_shape_prior); its inner triplane holds the same guess as its output, so not worth a second test.
