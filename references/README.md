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

## Video to a physics world (checked 4 Dec 2026)

No one has one trained model that takes plain one-camera video, keeps a world of many bodies in an engine, corrects it every frame, and is scored on 3D points seen, hidden or ahead. The real-to-sim work fits each video or chains ready models, mostly with a fixed camera or one object, scored on masks, pixels, stability or questions. The trackers are scored on points and keep no world. No study compares an explicit world and a model with none on the same 3D point test. No 2026 survey of the field found; the nearest is the Awesome-Real2Sim list (Real2SimLab, arXiv 2611.34849). Read by a research agent: VideoPhysEdit and SparTrack3D in full, OVOW's code and page, the rest mostly abstracts.

- VideoPhysEdit (arXiv 2609.35134): fixed-camera video to spheres and boxes with pose, speed, mass, friction, bounce in PyBullet; a search on mask IoU per video, about 8 min; 20 synthetic scenes. Code not out (the repo is a README and assets), only its benchmark.
- OVOW (ECCV 2026, arXiv 2606.31388, `yisuanwang/OVOW`): one video to whole meshes, 6-DoF paths and URDF/GLB by chained ready models (Qwen3-VL, SAM3, FLUX.2, Hi3DGen, VGGT, FoundationPose), no training. Motion is tracked, not simulated; no mass; 17% of scenes unstable.
- PersistGS (arXiv 2606.03479): multi-view video to per-object Gaussians carried through occlusion by the Newton engine, fitted per scene; 0.19 dB from the true-path bound.
- Δynamics (CVPR 2026, arXiv 2605.20576): a 3B VLM writes the scene for an engine, test-time search; CLEVRER only.
- ReconPhys, MatPhys, PhysVerse (arXiv 2604.07882, 2605.19386, 2612.04049): feed-forward, one soft object.
- DeXplicit (arXiv 2610.30781): 3D object motion first, then rendering, 27-40% lower moved-point error than PointWorld. Physical Registry (arXiv 2610.16365): explicit state in a video model, +9.9 on Physics-IQ Verified.
- Through the engine: per-scene differentiable engines (PersistGS, MonoPhysics, MOSIV), end to end only in a one-particle toy (PIT, arXiv 2604.16895), learned simulators taught by rendering (3DGSim, NGFF and its 640k-video GSCollision set), or search at test time with no gradient (VideoPhysEdit, Δynamics). No RL through an engine for this task found.
- Against implicit models: WRBench (arXiv 2606.20545, 23 video models) finds a thing that comes back into view resumes its old state; Tracking Is Not Permanence (arXiv 2610.07355) finds Cosmos loses an object carried in a container. But V-JEPA 2 learned containment after 3,000 steps on synthetic containers, and the Physics-IQ Verified top is 66.1 with no simulator entry.

## Judging the goal (checked 4 Dec 2026)

From two research agents and a check of SparTrack3D's tables; numbers marked unverified passed only through a summariser.

TAPVid-3D is still the standard: every 2026 tracker and 4D model found reports it (SparTrack3D, 4RROW, pi^4, ARROW, D4RT, TrackEverything). Full set 4,569 clips; minival 50 a subset. ADT has a moving camera and exact hidden positions from its digital twin; DriveTrack moves lidar points with the Waymo box (cars); PStudio has a still camera and positions from a multi-camera reconstruction. The files hold a 3D position in every frame; visibility is a separate flag, and the standard APD3D scores seen points only.

SparTrack3D (arXiv 2612.01257, 1 Dec 2026, Tables 1, 2, 8, read): scores hidden points as the same APD on the point-frames the truth calls hidden. Full length, VGGT-Omega depth, APD seen / hidden: ADT 51.9 / 28.6, DriveTrack 30.9 / 21.2, PStudio 31.5 / 19.9; TAPIP3D 48.5 / 21.9, 29.4 / 17.8, 30.4 / 15.6. A moving object fully hidden in 5.7% of frames on ADT, 1.7% on DriveTrack, 0.5% on PStudio; 32.4% of point-frames on its own BEHAVIOR-1K container set (140 videos, release not stated). Long hiding is tested only on synthetic data.

SparTrack3D hidden APD, code and depth handling (checked 6 Dec 2026): no code is out. Its project page (mingqij.github.io/spartrack3d) says "Code (Coming Soon)" with a link to #, and the supplement says "We plan to release the model". Read in the arXiv HTML through a summariser: Section 4.1 and Appendix D (first 100,000 of 103,336 characters). Section 4.1: APD_occ-P computes APD-P "on the ground-truth-occluded point-frames, with the same thresholds as on visible frames"; thresholds are "pixel thresholds {1,2,4,8,16} unprojected at the depth of each point"; predictions are "first aligned to the ground truth by a median scale". Nothing on near-zero depth, points behind the camera, a depth floor, a mask or clipping, so the paper does not say. Official TAPVid-3D code (google-deepmind/tapnet, tapnet/tapvid3d/evaluation/metrics.py, read lines 20-32, 190-215, 262-292) has no floor and no depth mask on the tolerance: `return gt_tracks[..., -1] / mean_focal_length[..., np.newaxis, np.newaxis]` (lines 23-28), then `pointwise_thresh = thresh * multiplier` and `np.sum(np.square(pred_tracks - gt_tracks), axis=-1) < np.square(pointwise_thresh)` (lines 274-278). So a ground-truth z of 0 gives zero tolerance, and a negative z gives a positive tolerance because it is squared. The only guards are `np.maximum(took, 1e-12)` on the query-frame depth used for scaling (line 211) and 1e-12 on the norms (lines 199-201). The metric counts only `visible` points, so for hidden frames SparTrack3D must have changed that mask.

Without the true intrinsics (our input), minival AJ3D / APD3D, unverified: ARROW DriveTrack 24.1 / 35.0, ADT 36.0 / 47.3, PStudio 14.1 / 20.1.

- Forecasting: Point4Cast's protocol, a clip cut at a frame and scored 1 and 10 frames on (it scores point maps; per point for us). PointMotionBench (MolmoMotion, 742 real test clips from HOT3D, WorldTrack, DAVIS; ADE, FDE, best of 5; licence not stated). VP-WorldBench has a simulated urban split of 500 clips.
- The world: no benchmark scores a whole physics world. World-frame tracking (WorldTrack; TAPVid-3D world coordinates on ADT and DriveTrack), video depth (Sintel, Bonn, KITTI) and camera paths (Sintel, TUM, ScanNet) are the recognised 4D parts. Physical properties: IRIS (arXiv 2603.16432, 240 real lab videos), RigidBench's test set. Physics-IQ (396 real clips, still camera) needs video out, so a renderer first.
- Streets: DriveTrack is the only street set 2026 trackers report; TAPVid-MV (arXiv 2609.01899) has a 50-scene Waymo subset. No real walking video with 3D truth for other things found.

## What is new, as far as found (5 Dec 2026)

Not new alone: a world frame with object-level rigid bodies fitted to the pixels (multi-body bundle adjustment: DynoSAM, VDO-SLAM), rigid grouping from motion (SpatialTracker), a still and moving split (SpatialTrackerV2, SparTrack3D), physics for a hidden body (PersistGS), engine versions picked by a later frame (a particle smoother: Duff 2011, ADEPT 2019, PBPF 2023). New as far as found: a point tracker whose answers are read off a world of bodies; hidden points placed by their cause; on ordinary video with no known object models; scored on hidden points by cause.

## Bodies and hidden points (checked 5 Dec 2026)

For the body world in docs/design.md. From a Sonnet search; SparTrack3D and PersistGS read in HTML, the rest from abstracts and summaries, so absence claims are soft.

- Object-level dynamic SLAM keeps a camera, a still map and rigid bodies with poses, fitted per video: DynoSAM (arXiv 2501.11893), VDO-SLAM (arXiv 2005.11052, a constant-motion prior through missed masks), DynaGSLAM (WACV 2026, kinematic prediction), SegFusion (long hiding hurts). None answers asked points, reports TAPVid-3D, or uses physics for unseen bodies. Co-Fusion, MaskFusion, ClusterVO, DynaSLAM II not read.
- Trackers with bodies: SpatialTracker (arXiv 2404.04319) learns a rigidity embedding, clusters rigid parts and uses an as-rigid-as-possible loss, the closest to our grouping; SpatialTrackerV2 splits camera, geometry and object motion and drops moving points before bundle adjustment; Shape of Motion and MoSca move points by a few shared rigid motions, fitted per video; OmniMotion tracks through hiding from one canonical volume. None places hidden points by cause.
- SparTrack3D (arXiv 2612.01257): VGGT-Omega depth and cameras for every method, world coordinates, a per-point dynamic probability, no bodies, no physics. Hidden APD on the full TAPVid-3D: 23.2 (TrackEverything 21.1, TAPIP3D 18.4). It notes most hidden TAPVid-3D points are still or briefly hidden.
- Physics for a hidden body: PersistGS (arXiv 2606.03479) fits friction and starting speed per scene with the Newton engine, 5 seeds, the best by fit on seen frames, one trajectory through the hiding; PBPF (2025) weights physics particles by what is seen for pose tracking under heavy occlusion; Kandukuri et al. use an EKF, not particles. A targeted search (5 Dec, about 10 queries, abstracts only, no cited-by lists) found that picking by the frame where the body comes back is the particle update of a physics particle filter, old since Duff et al. (ICRA 2011, a rigid-body engine as the motion model, through occlusion, real video of pushes) and ADEPT (Smith et al. 2019, beliefs kept while hidden); blending the leftover back over the hidden span is a smoother. Not a claim of ours. Their outputs are object poses of known models, never asked points on ordinary video.
- Engines (Sonnet search, docs and PyPI read): MuJoCo Warp 4.1.0 (1 Dec 2026, Apache-2.0) batches worlds on the GPU, has a bitwise-deterministic flag and mesh contacts, no gradients; Newton 1.8.0 builds on it; Genesis has weak determinism evidence; Isaac Lab is heavy. PyBullet stays for laptop checks.
- Ready cameras (Sonnet search): VGGT-Omega (gated weights, likely non-commercial; about 26 GB for 300 frames on an A100) is what SparTrack3D uses; on 8 GB, VGGT-Long in chunks (Pi3X) or ViPE in long mode with Depth Pro 2. MegaSaM is what TAPIP3D used, about 5 times slower. No camera model reports on ADT; a straight-line baseline can game ATE (arXiv 2611.00482), so check RPE too.

### Depth Pro 2 (read 5 Dec 2026)

Hu, Mihajlovic, Duong, Lipson, Dong, Delaunoy, Richter, Koltun (Apple), arXiv 2611.26603, 19 Nov 2026. Page: apple-aiml-research.github.io/ml-depth-pro-2. Read from the PDF text: all of the main text, Tables 1-6, Appendix B.1 and B.3 (Tables 8, 9, 12), E.2, E.3 (Table 20-22, Figure 10) and F. Skimmed: appendices A, C, D, E.1.

- Window study (E.3.1, Figure 10, 300-frame DynamicReplica at 720p, true focal length): N 1 to 64 with K 0 cuts jitter 0.860 to 0.280; N 8 gives over 85% of that cut. Full 300-frame pass: 0.279. Default N 16 / K 4: jitter 0.291, 21.7 FPS, 10 GiB, metric delta1 99.2. Best seen 0.269 (N/K 48/24, 64/32, 96/48). Overlap lowers jitter and leaves depth accuracy about unchanged. Unbuffered cache C 16 gives 0.300, flat from C 32 (0.289); we recommend C 16.
- Metric accuracy (Tables 2, 3, 8, 9, H+): delta1 is the share within a factor 1.25, so it is a loose bar. Indoor delta1, true focal / predicted: iBims 94.4 / 86.6, Middlebury 73.9 / 79.1, Booster 65.7 / 43.1, HAMMER 89.4 / 86.3, ETH3D 97.8 / 91.8. Video, 50-frame clips: KITTI 98.1, Sintel 51.2, Spring 51.7, DyDToF 86.2. AbsRel indoor: iBims 0.086, HAMMER 0.127, ETH3D 0.093, Middlebury 0.210, Booster 0.230; Sintel 0.338. ARKitScenes validation delta1 92.4 (Table 21). No ADT, Aria or egocentric set; no near-range (0.3-0.6 m) breakdown.
- Temporal consistency (F.1, Table 5): jitter is the mean frame-to-frame change of the log-depth error along true point tracks, after one scale and shift per video. H+ gets 1.39 Sintel, 0.86 Spring (best of 25). It is a per-step change, not a drift measure. Table 12 (TAE, ScanNet 170 frames) uses N 64 / K 32.
- Scale over a long video: buffered clips are processed independently and blended linearly in the overlap (3.3). Nothing enforces or tests one scale across a 300-frame video; E.3 reports only jitter and delta1 (98.8 to 99.3).
- Geometry: training uses a multi-view consistency loss with true poses (3.2), but the model takes no camera pose or motion input. It sees only frames, cross-frame attention and a focal length. Dropping cross-frame links raises jitter 0.24 to 0.84 (Table 20).
- Limits: the paper has no limitations section. It notes that long-clip jitter gains stop at N 64, that TAE is unreliable on sparse depth (B.3), and that it is less accurate without the true focal length (Table 2).

- Baselines (Tables 2-5, 8-12): VGGT-1B, VGGT-Omega (VGGT-Ω-1B), Pi3 (not Pi3X), DA3-NGL, Video Depth Anything (VDA-L) and MapAnything are in. MegaSaM is not. Metric tables 2, 3, 8, 9 have no fit and use true focal; only DA3-NGL and MapAnything of these appear there, VGGT, VGGT-Omega, Pi3 and VDA are only in relative tables (4, 5, 10-12), and the paper does not say why. Table 3 / 9 (50 frames, true focal) delta1 / AbsRel, DA3-NGL vs H+: KITTI 95.7 / 0.098 vs 98.1 / 0.090; Sintel 30.3 / 0.525 vs 51.2 / 0.341; Spring 16.9 / 0.531 vs 51.7 / 0.259.
- Consistency, one scale and shift per video, Sintel / Spring jitter x100 (Table 5): H+ 1.39 / 0.86; VGGT-Omega 2.36 / 0.99; Pi3 2.13 / 1.04; VGGT 2.61 / 1.02; DA3-NGL 2.47 / 1.16; VDA-L 2.55 / 0.88. Table 12 TAE (Sintel, Spring, ScanNet, Bonn, KITTI): H+ 2.05, 0.90, 0.51, 3.61, 4.04; VGGT-Omega 9.99, 0.95, 0.54, 3.61, 3.45; VGGT 4.65, 0.91, 0.46, 3.07, 3.68. Table 11 (per-frame affine fit, delta1 Sintel): H+ 88.8, VGGT-Omega 83.7.
- Protocols differ: our Sintel AbsRel 0.338 is metric, no fit, 50 frames (Table 8). VGGT-Omega's 0.094 is after a per-sequence scale fit. They are not comparable; a fit removes the scale error that the 0.338 contains. The paper has no per-sequence-fit AbsRel table.

Quotes: "we recommend 16-frame clips with an overlap of 4 frames as the default" (E.3.1). "Overlap reduces jitter while leaving depth and boundary accuracies largely unchanged" (E.3.1). "we fit one scale and shift per video" (F.3, for jitter). "we blend the two predictions with weights that change linearly" (3.3). "omit any encoding of frame order" (3.1). "depth accuracy is largely unaffected" (E.3, by clip length).

For our 1% bar: the paper tunes N and K for jitter, about 0.3% per frame step after a per-video fit, and says N and K barely change accuracy, so larger windows will not fix a 2-8% scale wander. Its accuracy is delta1 (25%) and AbsRel of 0.09-0.23 on indoor sets, and it never tests scale held over clips, so a 1% bar needs our own correction (scale from the room or from other points) on top.

## Depth and camera from video (checked 5 Dec 2026)

For a depth within 1% at one scale over 300 frames and a camera within 0.5 degree. From a Sonnet search, about 14 web searches and 14 page reads through a summariser, so numbers are not checked against the PDFs. Read as HTML, mostly the tables: VGGT-Omega (Tables 1, 2, appendices A to C), SpatialArena (arXiv 2611.32816, Sections 3 to 5), SparTrack3D (Tables 1, 2, 6, 13), DyFN (arXiv 2605.25308), WildPose (arXiv 2605.12774), SpatialTrackerV2 (Tables 2, 3). Only the abstract or a project page of MetricTrail, LoGeR, Jojo4D, VGGT-Long, ViPE (README). Not read: MapAnything, Pi3X, Depth Anything 3 papers (their numbers come from the VGGT-Omega table). The surveys found (arXiv 2604.14025, 2609.39960) cover feed-forward scene modelling and 4D reconstruction, not video depth; SpatialArena is the nearest 2026 benchmark study (52 models). No paper tests ADT or Aria for camera or depth, nor scale held over 300 frames at a 1% bar.

- VGGT-Omega (arXiv 2605.15195, CVPR 2026 oral, 1B weights gated on Hugging Face, licence not stated): Table 2 video depth AbsRel / delta1, Sintel 0.094 / 89.9 (1B), DA3 0.118 / 86.1, Pi3 0.144 / 82.5, MegaSaM 0.207 / 74.1; TUM-Dynamic 0.040 vs DA3 0.049, MegaSaM 0.083. Table 1 pose AUC@3 degrees, Sintel 35.5 vs MegaSaM 22.5, DA3 16.2; TUM-Dynamic 30.0 vs 15.4, 20.8. Scale is per-sequence fitted, not metric. Memory on an A100 at 624x416: 13.4 GB at 100 frames, 43 GB at 500; one 80 GB A100 holds about 1,250 frames; about 50 times faster than MegaSaM.
- SpatialArena (Tables 3, 7, 15, Section 5): VGGT-Omega first overall (87.4), then Pi3X (84.3). Video depth AbsRel on its own walking captures: VGGT-Omega 11.0%, video depth models 37 to 51%. But drift on short walks 66% for VGGT-Omega, 42 to 221% for feed-forward models; only Pi-Long (13.8% short, 27% large) and ABot-Recon stay under 50% on long ranges. Single networks hold scale badly over long walks; chunking with loops helps.
- SparTrack3D Table 6: MegaSaM to VGGT-Omega as the geometry raises TAPVid-3D visible AJ-P 19.8 to 28.2, hidden 8.0 to 11.2. Its ADT numbers (APD 51.9 seen) are with VGGT-Omega.
- ViPE (arXiv 2508.10934, README 5 Dec): dense bundle adjustment on DROID flow, with a metric depth prior; Depth Pro 2 (16 FPS L) or Depth Anything 3 as the prior; ViPE-Long (metrictrail, Nov 2026) keeps memory flat. Apache-2.0 code; MetricTrail weights non-commercial. No numbers on dynamic video found.
- WildPose (Tables 1 to 4, 2605.12774): a DROID-style bundle adjustment with MASt3R features, a motion mask and a MoGe-2 metric prior. ATE cm, Wild-SLAM MoCap 0.39 vs MegaSaM 2.40, ViPE 2.59, VGGT 15.9; Bonn 2.36 vs 3.51, 2.93, 6.26; TUM-dynamic 1.57 vs 1.63, 1.58; Sintel 0.017 vs MegaSaM 0.018. Code not checked.
- SpatialTrackerV2 (Tables 2, 3, aligned by scale and shift, so not metric): Bonn AbsRel 0.028 vs MegaSaM 0.037; Sintel 0.199 vs 0.185; TUM-dynamic ATE 0.012 vs 0.013 m. About 5 to 10 s per 100 frames; MegaSaM 5 to 10 min.
- DyFN (2605.25308, CC BY 4.0): a small module on MoGe that holds scale and shift frame to frame; Bonn 0.044, KITTI 0.062; its 500-frame scale plot has no numbers. Evidence that frame-to-frame scale is the weak part, not a fix at 1%.
- Not usable: Jojo4D (2611.37946) needs two or more cameras; MetricTrail and LoGeR are on car or walk data at metre-scale drift.

Quotes (via the page summaries, not checked in the PDFs): "temporal inconsistency is largely driven by frame-to-frame scale-shift instability" (DyFN, Section 1). "We assume the model can learn to estimate depth for dynamic pixels" (VGGT-Omega, Appendix A.4). "the model's performance drops significantly in the presence of strong motion blur" (VGGT-Omega, Appendix C). Aria glasses move fast and blur, so this one matters.

Answer: the best accuracy comes from a network and a fit, not a network alone. Up to scale, VGGT-Omega is best by a wide margin on depth and camera; no single network keeps one metric scale over a long walk, and our 1% bar is far under any reported number (the best indoor AbsRel is 3 to 5%). First test on the 12 ADT clips: VGGT-Omega in one pass for camera and relative depth, then one scale per clip fitted to Depth Pro 2 on all frames (the median over frames and pixels), scored on the bars (scale spread over the clip, ATE, RPE). Next, ViPE with Depth Pro 2 as the same comparison, and WildPose if its code is out. VGGT-Omega at 300 frames needs about 26 GB, so on the 8 GB laptop use chunks or NSCC.
- Changes to the Ready cameras line: ViPE-Long with Depth Pro 2 is now a released pipeline (Nov 2026), and VGGT-Omega's memory is measured above; VGGT-Omega output is up to scale, so SparTrack3D's world needs a scale from elsewhere.

## Training data (checked 4 Dec 2026)

No set has physics labels, things that move by themselves and a street walk together. Read by a research agent: training-mix tables of ARROW, pi^4, MoGe-4D; paper sections of the sets; data pages where named.

- Syn4D (May 2026, CC BY 4.0): people, animals, robots as meshes moving vertex by vertex, so every hidden point is known; UE5, 30 fps, 3.75 TB, mostly orbiting cameras, no physics labels. ARROW's largest share; co-training 4RC on it lifted dense APD 58 to 74 on one test.
- PointOdyssey (MIT, 185 GB) and Dynamic Replica (CC BY-NC): in every 2026 tracker mix read; tracks from mesh vertices.
- SynthVerse (Feb 2026, CC BY-NC-SA, 48K sequences): fine-tuning TAPIP3D on it moved ADT AJ3D 21.6 to 22.9, DriveTrack 14.6 to 15.1. Large synthetic sets add about 1 AJ3D on real tests.
- PhysInOne (Apr 2026, CC BY-NC-SA): UE5 Chaos, friction, density, restitution per material, about 107 TB, still and circling cameras, nothing moves by itself.
- GameRealm, TrajRealm (Nov 2026): game footage with 3D tracks; hidden points and licence unclear. RigIDTrack (MoGe-4D): not released.
- Real: Stereo4D (labels CC BY 4.0, videos from YouTube, seen points), DriveTrack (non-commercial), ADT (laser-scanned objects, non-commercial), MolmoMotion-1M (seen points).
- To make our own: Kubric again at real size (true sizes, gravity, 24 fps, a walking camera at eye height), with animated people (BEDLAM2 or Mixamo) for the cheap way; UE5 streets (CARLA 0.10, SimWorld) with a per-vertex export, as Syn4D has, for the real-looking way. Nobody has released such an export for streets.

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
- RigidBench (arXiv 2608.15555, `swarnim-j/RigidBench`): photo-real Blender scenes with Bullet physics, 5,000 clips of 49 frames; per object pose, speed, contacts, mass, friction, bounciness. Its point tracks drop hidden points; the meshes would give them. The camera does not move in a clip. Only the 100-clip test set is online (Zenodo, 18.2 GB, CC BY 4.0); the training clips are made with its code and a BlenderKit account, some assets paid (checked 4 Dec 2026).

### Shape priors to try as a layer (checked 4 Dec 2026)

No one has measured any of these on objects as small as Kubric's (20-60 px), nor whether frozen image or video features hold an object's back at all; we test it ourselves, scoring only each object's never-seen side against its true mesh, against the seen points mirrored through the centre.

- ShapeR (`facebookresearch/ShapeR`, CC BY-NC): posed frames, sparse 3D points and masks in, our model's own inputs; trained with low resolution and occlusion; about 1.5B. Its training meshes may include GSO.
- TripoSG VAE (`VAST-AI-Research/TripoSG`, MIT): points in, a set of 2048 x 64 codes out, a distance-to-surface decoder; fits 8 GB. The cheapest points-in layer.
- Hunyuan3D 2.1 VAE and Omni (`Tencent-Hunyuan/Hunyuan3D-2.1`, Tencent licence): points in, with training code; Omni also takes partial points.
- SAM 3D Objects shape stage (gated, SAM Licence allows fine-tuning): crop, mask and image in, a 16^3 x 8 code, 1 or 4 steps distilled, about 3.4 GB in bf16; its encoder takes a 64^3 grid, not points. Flat backs reported when the back is unseen.
- TRELLIS / Amodal3R (MIT / CC BY): the only results on hidden GSO objects; images in, not points.
- Frozen backbones: WAN 2.1 video features held the most 3D in probes (visible surfaces only); VGGT-style geometry features beat DINOv2 for filling hidden surfaces (VolFill, arXiv 2605.31466). Hints say a small head on frozen features will not reach the back without tuning.
- TripoSR: tested (runs.md, triposr_shape_prior); its inner triplane holds the same guess as its output, so not worth a second test.

### Shape priors, update (checked 5 Dec 2026)

How: about 12 web searches (amodal 3D from video, object-level SLAM with shape priors, SAM 3D follow-ups, partial-point completion, hand-held object video, surveys), then each candidate's arXiv page read through a page-reader tool. Read in the body: MV-SAM3D, Scene-SAM3D, RecGen (first 100k of 150k characters), Axolotl3D (first 100k of 150k), Points-to-3D, 2609.10531, ForeHOI, Lift4D. GenIA only through its alphaxiv summary page. Not read: AnchorComplete, SymmFusion, GenPC, DeOcc-1-to-3, the hand-object survey 2607.28394 (search snippets only). Code pages were not opened; licences are those the papers state, mostly none. No 2026 survey on amodal 3D completion turned up. Runtimes and memory are mostly unreported, so speed on an 8 GB card is unknown for all of them.

Video, never-seen side, scored: none found. Every paper below scores the whole shape, or held-out views, never the unseen part apart. Closest proxy: Ground-truth Sided Distance (GT points to prediction) in 2609.10531.

- Axolotl3D (arXiv 2607.20660, NVIDIA): fine-tunes Hunyuan3D 2.1; up to 6 posed images, per-view visibility masks, cameras and a partial point cloud in, a mesh out. Table on Toys4K, single view: F-score 0.922, CD 0.216 vs ShapeR 0.792, 0.398; six views F 0.977, ShapeR vIoU slightly higher. Real MVImgNet only as pictures. Normalised cube, so no metric scale. Trained on 8 A100; no cost, code or licence stated. Closest to our bodies' inputs.
- Points-to-3D (arXiv 2603.18782): TRELLIS fine-tuned to inpaint a latent from a voxelised visible point cloud plus an occupancy mask; points can come from VGGT. Toys4K CD 0.013, F 0.964 vs TRELLIS 0.034, 0.832; with VGGT points CD 0.024. Real inputs (Pix3D) qualitative only. Code and licence not stated.
- MV-SAM3D (arXiv 2603.11633, code devinli123/MV-SAM3D): training-free; several posed views and masks in, SAM 3D latents fused, sparse voxels and Gaussians out. GSO-30 CD x1e-3: 2 views 20.2, 5 views 17.3, single-view SAM 3D 42.0. Gains stop at 3-5 views. Occlusion shown by pictures only. A100 80 GB, no timing, licence unstated.
- Test-time partial observations (arXiv 2609.10531): guides SAM 3D or MV-SAM3D with depth rays (surface voxel occupied, voxels before it empty). GSO-30, 1 view: CD 7.84 vs SAM 3D 16.8; SD 36.5 vs 53.5. With 2 and 5 views, SpaceControl beats it on CD (0.70 vs 1.45 at 5 views). Depth was rendered from the true mesh; no real clutter. No code link seen.
- Scene-SAM3D (arXiv 2607.16805): posed views, instance masks and estimated depth in; Replica and ScanNet++ (real); scene CD 31% lower than SAM 3D plus ICP on ScanNet++, but instance CD only 57.36 vs 58.51. 10 views 35 s on H200. Code promised.
- RecGen (arXiv 2604.27106): one or two RGB-D views and masks; mesh and pose out; real occluded sets (LM-O, HB, HOPE). HB, 1 view: ADD-SB 73.8 vs 54.6 for SAM 3D, CD 0.032 vs 0.033. 1.8x faster and 1.6x less memory than SAM 3D. Gap grows with occlusion. Code unstated.
- Over a video: ForeHOI (arXiv 2602.06226) gives a TRELLIS mesh and per-frame poses from a hand-object clip, 1.1 min a clip; HO3D CD 0.79 cm, F@5mm 69 (HOT3D 1.03 cm, 60.5); trained on synthetic only; it fits a one-object, hand-held clip. Lift4D (2606.23688) uses SAM 3D per frame, 30 min for 32 frames on H200, scored on novel views only. GenIA (2610.12388) refines SAM 3D per object by 100 test-time steps; offline. None updates a guess frame by frame.

Quotes:
- GenIA, results page: "not proof of a universal advantage on unseen surfaces" (via the alphaxiv summary, secondhand).
- ForeHOI, abstract: "within one minute" (its table says 1.1 min).
- DeOcc-1-to-3, search snippet: "first benchmark for occlusion-aware reconstruction" (paper not opened).

Fit and first test: Axolotl3D and Points-to-3D take what our bodies hold (posed frames, masks, partial points); Axolotl3D also takes views, so it should be tried first, once its weights are out. Points-to-3D on a VGGT-style point set is the cheaper second. Until weights appear, MV-SAM3D (code exists) is the one to run. Test on our rule: score only the never-seen side, against the mirrored seen points. Re-run it each time more of the body is seen, since none of them updates by itself.

### Shape networks, release check (5 Dec 2026)

How: each candidate's GitHub README and Hugging Face card opened through a page reader (TripoSG, Hunyuan3D-2.1 incl. its hy3dshape folder and LICENSE file, Hunyuan3D-Omni, TRELLIS, TRELLIS.2, sam-3d-objects incl. setup.md, ShapeR, MV-SAM3D, Direct3D-S2, Step1X-3D); Axolotl3D and Points-to-3D through their arXiv and project pages plus a search for a repo. Not opened: Hugging Face file lists (the reader showed none), ShapeR and SAM 3D licence files. One 2026 search for partial-point or posed-view shape generators found nothing new beyond the papers above. Speeds and training memory are mostly unstated.

Columns: weights / code / licence / input / latent and output / size and memory / partial-input results.

- TripoSG (VAST-AI): VAE and 1.5B rectified-flow weights out / inference only; VAE encoder needs one line uncommented / MIT / image; the VAE also takes surface points / 2048 latent tokens, mesh out, normalised / 1.5B flow; at least 8 GB for inference; no speed / none.
- Hunyuan3D 2.1: shape DiT (3.3B) and paint (2B) out; VAE weights not named on the page / DiT training code (8 GPU DeepSpeed, mini overfit set, a fine-tune config); no ShapeVAE training script, no LoRA / tencent-hunyuan-community: not valid in the EU, UK and South Korea; over 1M monthly users needs a Tencent licence; outputs may not be used to improve other models except Hunyuan3D 2.1 derivatives / one image / token set, mesh, normalised / 10 GB shape inference; training memory unstated / none.
- Hunyuan3D-Omni: 3.3B weights out / inference only / same Tencent licence / image plus one control: point cloud, voxel, bbox or skeleton / as 2.1 / 10 GB / none shown; point control is the easiest one in its training.
- TRELLIS: 342M to 2B; all VAEs inside the image-large repo / training code out / MIT / image or text / sparse voxel structure then structured latent; Gaussians, radiance field or mesh; normalised / 1.2B image model; at least 16 GB (fails our 8 GB card) / none.
- TRELLIS.2: 4B out / training code out (SC-VAE and flow) / MIT / one image / sparse O-Voxel, 16x down, mesh with PBR / 4B; at least 24 GB; 3 s at 512, 17 s at 1024 on H100 / none.
- SAM 3D Objects: checkpoints gated on Hugging Face, encoder weights added 1 Jun 2026 / no training or fine-tune code in the repo / SAM Licence ("other") / image plus mask / Gaussians, mesh, pose and layout; metric scale unstated / at least 32 GB stated for inference / paper claims clutter and occlusion, no number here.
- Axolotl3D: no weights, code or licence link on the arXiv or project page / none / unknown / up to 6 posed images, visibility masks, cameras, partial points / Hunyuan3D latent, mesh, normalised / no size; trained on 8 A100 / occluded and clean on Toys4K and OmniObject3D.
- Points-to-3D: project page says code coming soon, no weights / none / paper CC BY 4.0 only / visible points plus occupancy (VGGT points allowed) / TRELLIS structure inpainting, voxels to mesh or Gaussians / unstated / Pix3D qualitative.
- ShapeR: weights out (facebook/ShapeR), not gated / inference and evaluation only / CC BY-NC 4.0, DINOv2 part Apache-2.0 / posed frames, sparse points, masks, captions; input comes from Aria MPS files / VecSet latent, rectified flow, VAE, mesh in metric scale / size not on the page (earlier note says about 1.5B); speed presets 4 to 16 views, 10 to 50 steps / trained with occlusion and low resolution per paper.
- MV-SAM3D: no own weights; uses SAM 3D and Depth Anything 3 / inference only / licence not named in the README / several posed views, RGBA masks, a DA3 depth file / SAM 3D latents fused, Gaussians / not stated / 2 to 5 views beat single view on GSO-30.
- Direct3D-S2: weights out / inference only / MIT / one image / sparse volume (SDF), mesh / at least 10 GB at 512, 24 GB at 1024; trained at 1024 on 8 GPUs per abstract / none.
- Step1X-3D: geometry 1.3B and texture 3.5B out / geometry and texture training code out (train.py) / Apache 2.0 / one image / perceiver latent, watertight TSDF, mesh / 27 GB with texture, 152 s for 50 steps / none.

Sweep, 5 Dec 2026 (new rows; same columns):

- 3D-Fixer (HorizonRobotics, CVPR 2026, arXiv 2604.04406): weights out (HorizonRobotics/3D-Fixer) / train.py, configs and the ARSG-110K data out / Apache-2.0 / one image plus a partly visible point cloud at the object's place (estimated depth from MoGe v2 is enough at inference) / TRELLIS fine-tuned: the cloud is voxelised to 64^3, encoded by TRELLIS's VAE, with its mask as a condition; sparse voxels, then Gaussians or mesh / size unstated; at least 24 GB (4090 tested); about 30 s a scene on a 5090 / built for occluded objects in scenes; MIDI testset object CD 0.060, F 67.5 vs MIDI 0.103, 53.6; known-empty cells not stated as an input.
- BLIP-3D (Salesforce, arXiv 2612.04855): three flows out (weikaih/BLIP-3D; the unified one soon) / training code out / code CC BY-NC 4.0, weights licence unstated / text or 1 to 4 unposed images / TRELLIS.2 structure stage (16^3 x 8 latent to 64^3 occupancy), then geometry and material latents at 512 / 1.29B per flow; training the structure flow about 135 GB a GPU at batch 8 / more views help the back (opposite-side similarity .804 to .858); no partial points.
- Pixal3D (TencentARC, SIGGRAPH 2026, arXiv 2605.10922): weights, training code and data tools out / MIT / image or posed views (camera matrix and field of view), pixel-aligned in the camera's frame / main branch on TRELLIS.2 (structure 32 to 64, shape to 1024), paper branch on Direct3D-S2 / about 1.3B a stage (inferred) / no partial-input result.
- Direct3D-V3 (DreamTech, Nov 2026): inference out, training code not yet / MIT code (the image enhancer is Qwen research licence) / image or an aligned coarse mesh / raw SDF voxel grid, no VAE, mesh / no size given / none; a coarse-mesh input could carry a partial shape but there is no result.
- TripoSplat (VAST, MIT): weights out / training code in a separate repo (the link 404s) / image / up to 262k Gaussians / not stated / none. Not a shape prior for us.
- TripoSF / SparseFlex (VAST, MIT): the 1024^3 VAE weights only, inference only / points or a mesh in, SparseFlex mesh out / at least 12 GB at 1024 / no generative stage.
- MIDI-3D (VAST, Apache-2.0, CVPR 2025): weights and code out / one scene image to several objects / not checked further.
- PartCrafter (MIT): weights and training scripts out (fine-tunes TripoSG's DiT, VAE frozen) / one image, parts count set / 1024 tokens a part; 8 GB for inference / no occlusion result.
- Mira-Scene (VAST, MIT code): stage 1 and 2 checkpoints and finetune configs out / one image to a scene of object meshes / not an object prior.
- Idol (speridlabs, Apache-2.0, Oct 2026): weights out / inference only / one image to up to 1M Gaussians / about 1.8B in total, 7.2 GB peak / no paper, no training code.
- Pixal3D and TRELLIS.2 quantised or converted copies (GGUF, ONNX, MLX), TRELLIS text models, Hunyuan3D-2 mini and multi-view (2mv, Tencent licence, image or views), Stable Fast 3D, SPAR3D, InstantMesh, TripoSR, LHM: seen in the lists; nothing new in design, not opened one by one.
- Hi3DGen (MIT code, Trellis-derived, normal bridging), Sparc3D (repo has only the README), UniLat3D (code link on its page, weights not confirmed), Ultra3D, CUPID, OmniPart, Coarse3D (arXiv 2610.41231, TRELLIS.2 structure stage with a VGGT image tower, 2.0B; no code or weights mentioned), MM-TRELLIS (arXiv 2606.24301, point-cloud guided, vehicles only; release not read), SpaceControl (arXiv 2512.05343, MIT code, training-free voxel or mesh control on TRELLIS; weights not stated, and it took depth rendered from the true mesh): no released training code or no partial-points input found, so not rows of their own.

How the sweep was done (5 Dec 2026): Hugging Face API lists for image-to-3d and text-to-3d by downloads (100 and 60), image-to-3d by newest (76), the VAST-AI organisation by newest, a TRELLIS name search by newest; the VAST-AI GitHub organisation page; the 3D Arena space (its page showed no scores, so no leaderboard standing was read; a search gave only an old TRELLIS second and Hunyuan3D first note); web searches for awesome lists (only 2024-era lists came up, none from 2026 were read) and for 2026 open shape models; two 2026 papers (surveys 2604.23629 first half only, and the Pixal3D paper related work) for names. Repo pages read for 3D-Fixer, BLIP-3D, Pixal3D, TripoSplat, TripoSF, Mira-Scene, PartCrafter, Hunyuan3D-Omni and 2.1, Hi3DGen, Sparc3D, SpaceControl; the 3D-Fixer paper through a page reader (first 100k of 103k characters). Hugging Face file lists and licence files were not opened, and the brief's other labs (Meta, ByteDance, Alibaba, NVIDIA, Stability, DeepSeek, Zhipu, Shanghai AI Lab) were covered only through these lists and searches, not through their own pages, so a release that is on none of them could be missing.

Better start than TRELLIS: 3D-Fixer. It is TRELLIS itself, fine-tuned by its authors to take a partly visible point cloud (64^3 voxels plus mask) in the structure stage, with weights, training code and Apache-2.0 out. Fine-tune it from there to also take known-empty cells; the saving is the partial-points input and the occluded-object training, which we would otherwise build. Close: Points-to-3D (same idea, no code), Hunyuan3D-Omni (point and voxel control, no training code, Tencent licence), Pixal3D (open, on TRELLIS.2, image or views only).

Reading: only three have released generative weights, training code and an open enough licence to take our points or views through our own conditioning: Hunyuan3D 2.1 (swap the image encoder for ours, as Axolotl3D did; Tencent licence), TRELLIS (MIT, but 16 GB and image-only, as Points-to-3D did) and Step1X-3D (Apache, image-only, 1.3B). TripoSG has the best licence and fit for 8 GB but no training code; its VAE is trainable by us.

### Prior knowledge for our shape network (checked 5 Dec 2026)

How: about 14 web searches and 12 page reads through a page reader, which answers from the first 100k characters (summaries, not full PDFs). Compute read from: Dora-VAE, TRELLIS, TripoSG, 3DShape2VecSet, Humt et al. 2511.11074, 64-vector VAE 2503.08737, POC-SLT 2411.05419, MGPC 2601.03660, DinoComplete 2605.26949, ShapeGen 2511.20624, LaS-Comp 2602.18735, AdaPoinTr. File sizes and licences from the Hugging Face API and GitHub pages. Not found: compute for Hunyuan3D 2.x ShapeVAE, CraftsMan VAE, SnowflakeNet, ODGNet; the WACV 2026 paper (Zakeri) gave a 403, snippets only; no paper that distils TRELLIS or Hunyuan3D into a small completion network; no completion test of Sonata, PTv3, Uni3D or OpenShape; no study of unseen-category quality against data and compute.

Path 1, from scratch. Reported compute, A100 hours where stated:
- Dora-VAE (Objaverse, about 400K meshes, whole shapes in): 32 A100 for 2 days, batch 2048, about 1,500 A100 hours. TripoSG VAE: 32 A100 for about 12 days, about 9,000 hours (flow stage 160 A100, 3 weeks more).
- Partial input, small: Humt et al. (ShapeNet, single depth image to latent set, real Kinect test): VAE 4 A100-80GB under 1 day, generator under 2 days, under 300 hours. DinoComplete (ShapeNet, 26M parameters, unseen categories and ScanNet): about 20 A40 hours. 3DShape2VecSet: 8 A100 for 1,600 epochs on ShapeNet, days not given.
- Objaverse scale, partial input: MGPC (1M pairs from 53K Objaverse and GSO models): 4 RTX 4090, 100 epochs, days not given; its metrics fall steadily from 250k to 1M pairs; POC-SLT (ShapeNet, 3 RTX 4090, VAE about 2 weeks) shows "clear deviations" on non-ShapeNet real objects; the Objaverse-trained WACV 2026 paper is the only latent completion model on all of Objaverse 1.0 (compute unread).
- Our estimate: ShapeNet-level, 20 to 100 A100 hours, but it fails on unseen kinds. A small partial-in network on 300K to 800K Objaverse objects, cached partial renders, about 500 A100 hours (range 300 to 1,500), that is 5 jobs of 4 GPUs for 24 h: half the budget and room for one or two retries, not a sweep. Quality on unseen categories at that cost is unmeasured by anyone.

Path 2 candidates (weights / licence / size / partial input / evidence):

| Candidate | Weights, licence | Size | Partial input and evidence |
|---|---|---|---|
| TRELLIS sparse-structure VAE | in TRELLIS-image-large, MIT, training code out | encoder 119 MB, decoder 148 MB (fp16) | 64^3 occupancy grid in; 3D-Fixer and Points-to-3D fine-tune it for partial clouds (see above) |
| TripoSG VAE | MIT, VAE has no training code | 0.97 GB file, 2048 tokens | surface points in, any-place decoder; no partial test |
| Dora-VAE 1.1 | Seed3D/Dora-VAE-1.1, Apache-2.0, training code listed | 2.2 GB file | 65k points in, whole shapes; no partial or unseen-category test |
| MGPC completion | MIT code, weights on Google Drive, test set only | not stated | partial points plus image; trained on Objaverse and GSO; real objects shown by pictures only |
| AdaPoinTr, PoinTr | MIT, ShapeNet-55 and 34, PCN | not stated | ShapeNet-34 unseen kinds CD 1.23 vs 0.73 seen; KITTI cars only |
| Sonata, PTv3 | Hugging Face facebook/sonata, 434 MB (small 155 MB), licence not on the card | about 108M | trained on scenes; no completion evidence |
| Hunyuan3D 2.1 VAE, Michelangelo | Tencent licence; GPL-3.0 | 656 MB; unstated | whole shapes in; no partial test |
| Uni3D, OpenShape, Point-MAE | weights out | 6M to 1B | meaning, not completion; no evidence found |

Quotes (read through the page reader, so secondhand):
- Dora-VAE, Sec 4.1: "32 A100 GPUs for two days using a batch size of 2048"
- Humt et al., Appendix A: "four NVIDIA A100 80GB GPUs in less than a day"
- TRELLIS, training: "64 A100 GPUs (40G) for 400K steps with a batchsize of 256"
- MGPC, results: "existing methods generally fail to recover complete object geometries in unseen real-world scenarios"
- POC-SLT, results: "clear deviations from the ground truth"
- Dora-VAE, Appendix A: "approximately 400,000 3D meshes carefully filtered from Objaverse"

Recommendation: do not start from scratch at 500 A100 hours before a cheaper start has failed. Test path 2 first: the TRELLIS sparse-structure VAE (small, MIT, trainable, queried by trilinear lookup), our encoder trained on partial points plus carved empty cells to predict its latent (the decoder frozen, a latent distillation we propose; no paper found does exactly this), then fine-tune both on GSO-held-out Objaverse views. Dora-VAE 1.1 or TripoSG VAE is the fallback if a point-queried decoder matters. Keep path 1 as a small model on ShapeNet first (under 100 hours) as the control.

## Whole video or frame by frame (checked 5 Dec 2026)

For the loop question in docs/design.md (Open: streaming or the whole video). From a Sonnet search, about 20 searches and 16 page reads through a summariser. Read: Strasdat 2012 (PDF text, abstract, Sections 6 to 8 by search), HIST3R (PDF text, Table 7, appendix), CoTracker3 and Track-On (HTML tables), Metz, Heiden, PhysTwin, PAC-NeRF, SlotFormer, ContactGaussian-WM (HTML through a summariser). Abstract or search snippet only: Duff 2011, ADEPT, PBPF, Galileo, GIC, Suh, TTT3R tables, BAT3R, VGGT-Long, iSAM2, Huai. Numbers from summarisers are not checked in the PDFs.

- Strasdat, Montiel, Davison, "Visual SLAM: why filter?" (Image and Vision Computing 2012, preprint). Monte Carlo runs, stereo and monocular, accuracy by entropy reduction and RMSE against cost. Abstract: "keyframe bundle adjustment outperforms filtering, since it gives the most accuracy per unit of computing time". Conclusion: "it is usually more profitable to increase the number of features than the number of frames". Section 6: in the hardest monocular setting (low parallax, low overlap) "BA outperforms filtering by magnitudes, but increasing M helps the filter". It names the sliding window of Sibley et al. as BA for local motion, and says incremental BA (iSAM2) may cost less than batch BA for large maps, with no clear accuracy gain for local SLAM. Filters marginalise old poses; a joint Gaussian over all variables scales badly. It assumes known data association.
- Fixed-lag and iSAM2 (search snippets only): Forster et al. (arXiv 1512.02363) say filters are fast but lose accuracy to linearisation error, full smoothing is accurate but costly, and "it is not clear how to set the length of the estimation window". A VIO survey (arXiv 1906.03289): fixed-lag smoothers beat filters on accuracy but still suffer inconsistency from marginalisation. Huai et al. (arXiv 2102.08596), simulation NEES for pose, ideal 6: incremental fixed-lag 657, batch fixed-lag 800, iSAM2 9.3, their right-invariant fixed-lag 6.6.
- CoTracker3 (arXiv 2410.11831, Tables 1, 2), online window / offline full video, AJ and delta_avg. Kubric only: TAP-Vid DAVIS 64.5 / 76.7 vs 63.3 / 76.2; Kinetics 54.1 / 66.6 vs 53.5 / 66.5; RGB-Stacking 71.1 / 81.9 vs 74.0 / 84.9. With 15k real videos: DAVIS 63.8 / 76.3 vs 64.4 / 76.9; Kinetics 55.8 / 68.5 vs 54.7 / 67.8; RGB-Stacking 71.7 / 83.6 vs 74.3 / 85.2; mean delta_avg 76.1 vs 76.6. Dynamic Replica occluded delta 40.1 online vs 42.3 offline (visible 73.3 vs 72.2; AJ 66.4 vs 64.7). Quote: "The offline version tracks occluded points better and also improves the long-term tracking of visible points ... accessing all video frames at once helps to interpolate trajectories behind occlusions." The gap is under 1 point in most columns; the online version wins several.
- Track-On (arXiv 2501.18487, Table 1), frame-by-frame with memory, Kubric only: DAVIS AJ 65.0 / delta 78.0 vs CoTracker3 offline 63.3 / 76.2; RGB-Stacking 71.4 / 85.2 vs 74.0 / 84.9; Kinetics 53.9 / 67.3 vs 53.5 / 66.5. Quote: it "exceeds the performance of offline models that process the entire video at once" on DAVIS; offline models have "a clear advantage" of access to any frame. Windowed models "struggle with long video sequences due to restricted temporal coverage". Failure: thin surfaces, fast motion, scene cuts. Same architecture online vs offline in 3D: none found.
- HIST3R (arXiv 2611.12011, appendix Table 7), camera ATE after Sim(3), offline VGGT vs online, Sintel 50 frames / TUM-dynamics 90 / ScanNet 90: VGGT 0.172 / 0.012 / 0.035; CUT3R 0.213 / 0.046 / 0.099; TTT3R 0.201 / 0.028 / 0.064; StreamVGGT 0.251 / 0.061 / 0.161; HIST3R 0.195 / 0.023 / 0.057. Offline MonST3R 0.111 and Easi3R 0.110 beat VGGT on Sintel. Quote: online methods "creating an inherent gap". StreamVGGT and VGGT run out of memory on 7-Scenes sequences; only CUT3R-type and InfiniteVGGT run long.
- TTT3R (arXiv 2509.26645, text only; tables are figures): "2x improvement in global pose estimation over baselines" (CUT3R), 20 FPS, 6 GB; VGGT and StreamVGGT out of memory after about 150 frames on a 48 GB GPU; CUT3R "drifts on long sequences". BAT3R (arXiv 2610.16330) and HIST3R say the best online method does not yet match VGGT. VGGT-Long (arXiv 2507.16443, ICRA 2026, abstract only): chunks, overlap alignment, loop closure, kilometre scale, no retraining. A 2026 trend from search: feed-forward front end plus a classical back end (ARTDECO, M3, arXiv 2603.16844).
- Suh, Simchowitz, Zhang, Tedrake (ICML 2022, arXiv 2202.00817, abstract): stiffness and discontinuities make first-order simulator gradients biased; an alpha-order mix with zeroth-order is proposed.
- Metz et al., "Gradients are not all you need" (arXiv 2111.05803, HTML): chaos failure traced "to the spectrum of the Jacobian"; contact: "sharp changes in object velocity before and after a contact"; Brax Ant, 400 steps: "exponential growth in gradient variance as unroll length increases", "Long truncations uniformly fail to optimize"; truncation of about 10 steps helped but is biased; black-box estimators have "less pathological variance". Gradient clipping failed.
- Heiden et al., multiple shooting (arXiv 2109.08815, HTML): single-shooting likelihood is rugged; the multiple-shooting one "is significantly smoother and therefore easier to optimize". Real double pendulum, 10 windows, Table II, SVGD KL(real, sim) 8803 to 5204, MMD 0.72 to 0.04; SGLD MMD 2.12 to 0.08; NUTS and Emcee gain nothing. One real dataset.
- PhysTwin (arXiv 2503.17973, Tables 1, 3), whole-sequence fit, zero-order then first-order, seen-frame fit then held-out future: Chamfer / track error / IoU, reconstruction 0.005 / 0.009 / 84.4, future 0.012 / 0.022 / 72.5. Ablation future IoU: zero-order only 69.2, first-order only 65.7, both 72.5; first-order only misses non-differentiable parts such as spring links. Soft bodies, controlled interaction.
- PAC-NeRF (arXiv 2303.05512, HTML): gradient fit with Adam, initial velocity from the first 2 to 3 frames, "warm start the optimizer after initial collision events, followed by an optimization over the entire sequence"; about 1.5 hours on one 3090; ground plane known.
- ContactGaussian-WM (arXiv 2602.11021): trains on short 15-frame clips, tests longer; "the optimization landscape becomes notoriously rugged and ill-posed", "discrete contacts lead to gradient discontinuities"; a baseline (PIN-WM) fails to converge on fall-and-rebound. MOSIV (ICLR 2026, arXiv 2603.06022, abstract): per-object material fit through a differentiable MPM, geometry-aligned objectives needed.
- Duff, Moerwald, Stolkin, Wyatt, "Physical simulation for monocular 3D model based tracking" (ICRA 2011, abstract only; PDF refused): physics simulation inside a particle filter with pose noise or force noise; four videos of a robot pushing a block; "considerably better than a plain particle filter tracker", force noise best. Forward filter only as far as the abstract shows.
- ADEPT (Smith et al., NeurIPS 2019, project page and search only): perception to coarse ellipsoids, a particle filter with a stochastic physics engine that tracks through occlusion, resampling for non-standard events; beats network baselines at flagging impossible scenes. No numbers read. PBPF (Xu, Papallas, Dogar, arXiv 2211.13572, abstract only): physics-predicted particles, weighted by the camera, real time, better than DOPE and a constant-velocity filter under occlusion. Galileo (NeurIPS 2015) and GIC (arXiv 2406.14927): fit on the whole observed clip by short MCMC (Galileo) or a differentiable continuum (GIC); abstracts only. No found work uses a physics engine as the motion model of a particle smoother with a backward pass.
- SlotFormer (arXiv 2210.05861, HTML): burn-in then autoregressive rollout. OBJ3D burn-in 3 / 4 / 6 / 8: LPIPS 0.093 / 0.088 / 0.080 / 0.082; Physion accuracy improves with more observed frames. Rollout 44 steps; "Error accumulation is a key issue in long-term generation"; training on its own slots rather than true ones helps (LPIPS 0.080 vs 0.106 with teacher forcing). On OBJ3D PredRNN (33.68 PSNR) beats SlotFormer (32.40) on PSNR but not LPIPS (0.12 vs 0.08).
