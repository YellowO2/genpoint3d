# Searches

The log of every search and check, oldest first, moved here unchanged from README.md on 10 Dec 2026. README.md is the menu; each paper read has its own folder with summary.md. Undated early sections (Oct 2026) come first. The old Papers index of README.md is now the menu itself.

## 3D point tracking

| | paper | code | why it is on the list |
| --- | --- | --- | --- |
| TAPIP3D | arXiv 2504.14717 | `zbw001/TAPIP3D` | Our Kubric data and our metric both come from it. |
| DELTA | arXiv 2410.24211, ICLR 2025 | `snap-research/DELTA_densetrack3d` | The baseline the newest papers compare against most. Source of the Kubric3D numbers. |
| SpatialTrackerV2 | arXiv 2507.12462 | `henry123-boy/SpaTrackerV2` | Current best on TAPVid-3D. Tracks and estimates depth in one model. |
| 4RC | arXiv 2602.10094 | `Luo-Yihang/4RC` | Yihang's. 4D reconstruction from RGB only, where this project wants to end up. |

How these were chosen (9 Oct 2026): the two newest 3D tracking papers we found (arXiv 2609.34035 and 2605.12587) both compare against DELTA, TAPIP3D and SpatialTrackerV2. The 4D reconstruction papers (4RC, D4RT, SM4RT) compare against each other instead. Trackers are given depth and camera, reconstruction models estimate them; we are given both, so the trackers match our setup.

Details of what we read in the code of each are in the summaries: tapip3d, delta, spatialtrackerv2, 4rc (cloned, not read yet).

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

The metric (TAPIP3D `evaluation/tapvid3d_metrics.py`, ours in `genpoint3d/week14/train/tools/metrics.py`): the share of points within 1, 2, 4, 8, 16 px thresholds back-projected into 3D by depth (a far point gets a larger tolerance), averaged: APD3D. AJ3D also needs visibility right, so APD is always at or above AJ. Scored after a global median rescale, as TAPIP3D does.

## 3D forecasting

None reports per-point 3D forecasts on physics scenes like Kubric (checked 24 Oct 2026).

- MolmoMotion (arXiv 2606.18558): 3D trajectories in a metric world frame from text, 3 history frames and 8 points a call. PointMotionBench numbers, the autoregressive against flow matching comparison and the run that stopped are in references/molmo_motion/summary.md.
- MotionForesight (arXiv 2607.16192): one RGB video plus estimated depth, 15 frames ahead, a LoRA on the Wan 2.1 video model. SSv2: ADE 4.47 cm. Code not out when checked.
- Point4Cast (CVPR 2026, MERL): streaming video to 3D point maps and cameras for past, present and future; surfaces, no point identity. Trained on Kubric, PointOdyssey, Stereo4D. merl.com/publications/docs/TR2026-077.pdf
- RigidFormer (arXiv 2605.09196): learned rigid dynamics from object point clouds on Kubric MOVi-A/B; starts from the full true state, not video. FIGNet and HopNet are its mesh-based predecessors.
- Video-Point Model / VP-WorldBench (arXiv 2610.28594): posed cameras plus text, forecasts video and 3D tracks; APD 50.05 on simulated robot clips, 64 frames forecast.

The camera is an input in all of them, as for us; only the 4D reconstruction models (D4RT, 4RC) estimate it.

## 2D, for the idea only

- Gen-points, Generative Point Tracking and Forecasting (Lu, Cao, Feng, Owens, CVPR 2026): tracking and forecasting as one generative task, in 2D pixels. Code still empty when checked (Charles-Lu/Generative-Point-Tracking-and-Forecasting). Text in `gen_points/source/paper.txt`.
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

SparTrack3D (arXiv 2612.01257, 1 Dec 2026) scores hidden points as the same APD on the point-frames the truth calls hidden. Its numbers (Tables 1, 2, 8) are in references/spartrack3d/summary.md.

SparTrack3D hidden APD, code and depth handling (checked 6 Dec 2026): no code is out, and the paper does not say how it treats near-zero depth; the official TAPVid-3D code has no floor. The quotes and line numbers are in references/spartrack3d/summary.md.

Without the true intrinsics (our input), minival AJ3D / APD3D, unverified: ARROW DriveTrack 24.1 / 35.0, ADT 36.0 / 47.3, PStudio 14.1 / 20.1.

- Forecasting: Point4Cast's protocol, a clip cut at a frame and scored 1 and 10 frames on (it scores point maps; per point for us). PointMotionBench (MolmoMotion, 742 real test clips from HOT3D, WorldTrack, DAVIS; ADE, FDE, best of 5; licence not stated). VP-WorldBench has a simulated urban split of 500 clips.
- The world: no benchmark scores a whole physics world. World-frame tracking (WorldTrack; TAPVid-3D world coordinates on ADT and DriveTrack), video depth (Sintel, Bonn, KITTI) and camera paths (Sintel, TUM, ScanNet) are the recognised 4D parts. Physical properties: IRIS (arXiv 2603.16432, 240 real lab videos), RigidBench's test set. Physics-IQ (396 real clips, still camera) needs video out, so a renderer first.
- Streets: DriveTrack is the only street set 2026 trackers report; TAPVid-MV (arXiv 2609.01899) has a 50-scene Waymo subset. No real walking video with 3D truth for other things found.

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
- RigidBench (arXiv 2608.15555, `swarnim-j/RigidBench`): photo-real Blender scenes with Bullet physics, 5,000 clips; hidden points would come from its meshes. Details: references/rigidbench/summary.md.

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

- Axolotl3D (arXiv 2607.20660, NVIDIA): fine-tunes Hunyuan3D 2.1 on posed images, masks and a partial cloud. Closest to our bodies' inputs. References/axolotl3d/summary.md.
- Points-to-3D (arXiv 2603.18782): TRELLIS fine-tuned to inpaint from a visible point cloud. References/points_to_3d/summary.md.
- MV-SAM3D (arXiv 2603.11633, `devinli123/MV-SAM3D`): training-free, fuses SAM 3D latents from posed views. References/mv_sam3d/summary.md.
- Test-time partial observations (arXiv 2609.10531): guides SAM 3D with depth rays. References/partial_obs_sam3d/summary.md.
- Scene-SAM3D (arXiv 2607.16805): posed views, masks and estimated depth in; real scenes. References/scene_sam3d/summary.md.
- RecGen (arXiv 2604.27106): one or two RGB-D views and masks; real occluded sets. References/recgen/summary.md.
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

- 3D-Fixer (HorizonRobotics, CVPR 2026, arXiv 2604.04406): weights, training code and data out, Apache-2.0; TRELLIS fine-tuned on a partly visible point cloud at 64^3 plus a mask; at least 24 GB. Noisy-input reading, results and limits: references/three_d_fixer/summary.md.
- BLIP-3D (Salesforce, arXiv 2612.04855): text or 1 to 4 unposed images on the TRELLIS.2 structure stage; no partial points. References/blip_3d/summary.md.
- Pixal3D (TencentARC, SIGGRAPH 2026, arXiv 2605.10922): MIT, image or posed views; no partial-input result. References/pixal3d/summary.md.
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

Better start than TRELLIS: 3D-Fixer (see references/three_d_fixer/summary.md). It is TRELLIS itself, fine-tuned by its authors to take a partly visible point cloud, with weights, training code and Apache-2.0 out. Close: Points-to-3D, Hunyuan3D-Omni, Pixal3D.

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

## What is new, as far as found (5 Dec 2026)

Not new alone: a world frame with object-level rigid bodies fitted to the pixels (multi-body bundle adjustment: DynoSAM, VDO-SLAM), rigid grouping from motion (SpatialTracker), a still and moving split (SpatialTrackerV2, SparTrack3D), physics for a hidden body (PersistGS), engine versions picked by a later frame (a particle smoother: Duff 2011, ADEPT 2019, PBPF 2023). New as far as found: a point tracker whose answers are read off a world of bodies; hidden points placed by their cause; on ordinary video with no known object models; scored on hidden points by cause.

## Bodies and hidden points (checked 5 Dec 2026)

For the body world in docs/design.md. From a Sonnet search; SparTrack3D and PersistGS read in HTML, the rest from abstracts and summaries, so absence claims are soft.

- Object-level dynamic SLAM keeps a camera, a still map and rigid bodies with poses, fitted per video: DynoSAM (arXiv 2501.11893), VDO-SLAM (arXiv 2005.11052, a constant-motion prior through missed masks), DynaGSLAM (WACV 2026, kinematic prediction), SegFusion (long hiding hurts). None answers asked points, reports TAPVid-3D, or uses physics for unseen bodies. Co-Fusion, MaskFusion, ClusterVO, DynaSLAM II not read.
- Trackers with bodies: SpatialTracker (arXiv 2404.04319) learns a rigidity embedding, clusters rigid parts and uses an as-rigid-as-possible loss, the closest to our grouping; SpatialTrackerV2 splits camera, geometry and object motion and drops moving points before bundle adjustment; Shape of Motion and MoSca move points by a few shared rigid motions, fitted per video; OmniMotion tracks through hiding from one canonical volume. None places hidden points by cause.
- SparTrack3D (arXiv 2612.01257): VGGT-Omega depth and cameras for every method, world coordinates, a per-point dynamic probability, no bodies, no physics. Numbers in references/spartrack3d/summary.md.
- Physics for a hidden body: PersistGS (arXiv 2606.03479) fits friction and starting speed per scene with the Newton engine, 5 seeds, the best by fit on seen frames, one trajectory through the hiding; PBPF (2025) weights physics particles by what is seen for pose tracking under heavy occlusion; Kandukuri et al. use an EKF, not particles. A targeted search (5 Dec, about 10 queries, abstracts only, no cited-by lists) found that picking by the frame where the body comes back is the particle update of a physics particle filter, old since Duff et al. (ICRA 2011, a rigid-body engine as the motion model, through occlusion, real video of pushes) and ADEPT (Smith et al. 2019, beliefs kept while hidden); blending the leftover back over the hidden span is a smoother. Not a claim of ours. Their outputs are object poses of known models, never asked points on ordinary video.
- Engines (Sonnet search, docs and PyPI read): MuJoCo Warp 4.1.0 (1 Dec 2026, Apache-2.0) batches worlds on the GPU, has a bitwise-deterministic flag and mesh contacts, no gradients; Newton 1.8.0 builds on it; Genesis has weak determinism evidence; Isaac Lab is heavy. PyBullet stays for laptop checks.
- Ready cameras (Sonnet search): VGGT-Omega (gated weights, likely non-commercial; about 26 GB for 300 frames on an A100) is what SparTrack3D uses; on 8 GB, VGGT-Long in chunks (Pi3X) or ViPE in long mode with Depth Pro 2. MegaSaM is what TAPIP3D used, about 5 times slower. No camera model reports on ADT; a straight-line baseline can game ATE (arXiv 2611.00482), so check RPE too.

### Depth Pro 2 (read 5 Dec 2026)

ArXiv 2611.26603 (Apple), 19 Nov 2026. Windowed metric video depth (N frames, overlap K). Window study, metric accuracy, jitter, baselines, quotes and what it means for our 1% bar: references/depth_pro_2/summary.md.

## Depth and camera from video (checked 5 Dec 2026)

For a depth within 1% at one scale over 300 frames and a camera within 0.5 degree. From a Sonnet search, about 14 web searches and 14 page reads through a summariser, so numbers are not checked against the PDFs. Read as HTML, mostly the tables: VGGT-Omega (Tables 1, 2, appendices A to C), SpatialArena (arXiv 2611.32816, Sections 3 to 5), SparTrack3D (Tables 1, 2, 6, 13), DyFN (arXiv 2605.25308), WildPose (arXiv 2605.12774), SpatialTrackerV2 (Tables 2, 3). Only the abstract or a project page of MetricTrail, LoGeR, Jojo4D, VGGT-Long, ViPE (README). Not read: MapAnything, Pi3X, Depth Anything 3 papers (their numbers come from the VGGT-Omega table). The surveys found (arXiv 2604.14025, 2609.39960) cover feed-forward scene modelling and 4D reconstruction, not video depth; SpatialArena is the nearest 2026 benchmark study (52 models). No paper tests ADT or Aria for camera or depth, nor scale held over 300 frames at a 1% bar.

- VGGT-Omega (arXiv 2605.15195, CVPR 2026 oral): best up to scale on video depth and camera; per-sequence scale, not metric. Numbers and memory: references/vggt_omega/summary.md.
- SpatialArena (arXiv 2611.32816): VGGT-Omega first overall; single networks hold scale badly over long walks. References/spatial_arena/summary.md.
- SparTrack3D Table 6: MegaSaM to VGGT-Omega as the geometry raises TAPVid-3D AJ-P. Numbers in references/spartrack3d/summary.md.
- ViPE (arXiv 2508.10934): dense bundle adjustment on DROID flow with a metric depth prior; ViPE-Long keeps memory flat. Apache-2.0 code. Tables and quotes: references/vipe/summary.md.
- WildPose (arXiv 2605.12774): DROID-style bundle adjustment with a MoGe-2 prior. References/wildpose/summary.md.
- SpatialTrackerV2 (Tables 2, 3, aligned by scale and shift, so not metric): numbers in references/spatialtrackerv2/summary.md.
- DyFN (2605.25308, CC BY 4.0): a small module on MoGe that holds scale and shift frame to frame. References/dyfn/summary.md.
- Not usable: Jojo4D (2611.37946) needs two or more cameras; MetricTrail and LoGeR are on car or walk data at metre-scale drift.

Quotes from VGGT-Omega and DyFN (secondhand): in references/vggt_omega/summary.md and references/dyfn/summary.md. Aria glasses move fast and blur, so the motion blur one matters.

Answer: the best accuracy comes from a network and a fit, not a network alone. Up to scale, VGGT-Omega is best by a wide margin on depth and camera; no single network keeps one metric scale over a long walk, and our 1% bar is far under any reported number (the best indoor AbsRel is 3 to 5%). First test on the 12 ADT clips: VGGT-Omega in one pass for camera and relative depth, then one scale per clip fitted to Depth Pro 2 on all frames (the median over frames and pixels), scored on the bars (scale spread over the clip, ATE, RPE). Next, ViPE with Depth Pro 2 as the same comparison, and WildPose if its code is out. VGGT-Omega at 300 frames needs about 26 GB, so on the 8 GB laptop use chunks or NSCC.
- Recheck 6 Dec (Sonnet, about 5 searches and 8 page reads through a summariser, numbers unchecked): nothing found clearly better than ViPE as a package (pose, focal, dense metric depth, flat memory in ViPE-Long). ViPE v1.2.0 (Jun 2026) is 2.7 times faster. WildPose code and weights are out (GradientSpaces/WildPose, Apache-2.0), poses only, no sign of dense depth. No candidate is tested on ADT or Aria. Rival (fable): on dynamic TUM, ViPE, MegaSaM and WildPose tie, so the papers do not decide our case; ViPE masks movers by class, so hands and carried things may corrupt its pose; its metric scale is only the prior's. The deciding test is all three (ViPE with Depth Pro 2, VGGT-Omega scaled by Depth Pro 2, WildPose) on the 12 ADT clips, scored by static APD from tool depth and pose alone, plus focal and scale error per clip.
- Changes to the Ready cameras line: ViPE-Long with Depth Pro 2 is now a released pipeline (Nov 2026), and VGGT-Omega's memory is measured above; VGGT-Omega output is up to scale, so SparTrack3D's world needs a scale from elsewhere.

## Whole video or frame by frame (checked 5 Dec 2026)

For the loop question in docs/design.md (Open: streaming or the whole video). From a Sonnet search, about 20 searches and 16 page reads through a summariser. Read: Strasdat 2012 (PDF text, abstract, Sections 6 to 8 by search), HIST3R (PDF text, Table 7, appendix), CoTracker3 and Track-On (HTML tables), Metz, Heiden, PhysTwin, PAC-NeRF, SlotFormer, ContactGaussian-WM (HTML through a summariser). Abstract or search snippet only: Duff 2011, ADEPT, PBPF, Galileo, GIC, Suh, TTT3R tables, BAT3R, VGGT-Long, iSAM2, Huai. Numbers from summarisers are not checked in the PDFs.

- Strasdat, Montiel, Davison, "Visual SLAM: why filter?" (2012): keyframe bundle adjustment gives more accuracy per unit of computing than filtering. Quotes and sections: references/strasdat_why_filter/summary.md.
- Fixed-lag and iSAM2 (search snippets only): Forster et al. (arXiv 1512.02363) say filters are fast but lose accuracy to linearisation error, full smoothing is accurate but costly, and "it is not clear how to set the length of the estimation window". A VIO survey (arXiv 1906.03289): fixed-lag smoothers beat filters on accuracy but still suffer inconsistency from marginalisation. Huai et al. (arXiv 2102.08596), simulation NEES for pose, ideal 6: incremental fixed-lag 657, batch fixed-lag 800, iSAM2 9.3, their right-invariant fixed-lag 6.6.
- CoTracker3 (arXiv 2410.11831, Tables 1, 2): online window against offline full video, under 1 point apart in most columns. References/cotracker3/summary.md.
- Track-On (arXiv 2501.18487, Table 1): frame by frame with memory matches or beats offline CoTracker3 on DAVIS. References/track_on/summary.md.
- HIST3R (arXiv 2611.12011, appendix Table 7): online methods trail offline VGGT on camera ATE. References/hist3r/summary.md.
- TTT3R (arXiv 2509.26645), BAT3R (arXiv 2610.16330), VGGT-Long (arXiv 2507.16443): long-sequence reconstruction; a 2026 trend is a feed-forward front end plus a classical back end. References/ttt3r/summary.md.
- Suh, Simchowitz, Zhang, Tedrake (ICML 2022, arXiv 2202.00817, abstract): stiffness and discontinuities make first-order simulator gradients biased; an alpha-order mix with zeroth-order is proposed.
- Metz et al., "Gradients are not all you need" (arXiv 2111.05803): gradients through long unrolls and contacts fail. References/metz_gradients/summary.md.
- Heiden et al., multiple shooting (arXiv 2109.08815): window-wise likelihood is smoother. References/heiden_multiple_shooting/summary.md.
- PhysTwin (arXiv 2503.17973, Tables 1, 3): whole-sequence physics fit, zero-order then first-order. References/phystwin/summary.md.
- PAC-NeRF (arXiv 2303.05512): gradient fit with a warm start after the first contacts. References/pac_nerf/summary.md.
- ContactGaussian-WM (arXiv 2602.11021) and MOSIV (arXiv 2603.06022): physics-world fits through contact. References/contactgaussian_wm/summary.md.
- Duff, Moerwald, Stolkin, Wyatt, "Physical simulation for monocular 3D model based tracking" (ICRA 2011, abstract only; PDF refused): physics simulation inside a particle filter with pose noise or force noise; four videos of a robot pushing a block; "considerably better than a plain particle filter tracker", force noise best. Forward filter only as far as the abstract shows.
- ADEPT (Smith et al., NeurIPS 2019, project page and search only): perception to coarse ellipsoids, a particle filter with a stochastic physics engine that tracks through occlusion, resampling for non-standard events; beats network baselines at flagging impossible scenes. No numbers read. PBPF (Xu, Papallas, Dogar, arXiv 2211.13572, abstract only): physics-predicted particles, weighted by the camera, real time, better than DOPE and a constant-velocity filter under occlusion. Galileo (NeurIPS 2015) and GIC (arXiv 2406.14927): fit on the whole observed clip by short MCMC (Galileo) or a differentiable continuum (GIC); abstracts only. No found work uses a physics engine as the motion model of a particle smoother with a backward pass.
- SlotFormer (arXiv 2210.05861): burn-in then autoregressive rollout; error accumulates. References/slotformer/summary.md.

## Aria Digital Twin, ADT (checked 7 Dec 2026)

Read as web pages through a summariser on 7 Dec 2026; the data was not downloaded. What ADT has (size, object poses, meshes, camera, depth and masks, human), what it lacks (no mass, friction, bounciness, contacts or hand pose), how to get it (sign-up email, 3.5 TB, 14-day links) and how TAPVid-3D clips map to ADT sequences: references/adt/summary.md.

## Datasets for testing (checked Dec 2026)

Search for a test set that feeds true data to each step of the design: realistic moving-camera video, true camera and depth, true meshes and poses, true physics values, people with hands, point tracks, downloadable. Criteria 1 to 7 in that order. Searched with web search (arXiv, project pages, Hugging Face, GitHub), then project pages and dataset cards read through a summariser (second-hand, 7 Dec 2026); only Syn4D's paper text and the PhysInOne paper HTML were read in part (first 100K characters). Nothing downloaded. No dataset has all of 1 to 7; none has mass, friction and bounciness together with real-looking people moving objects.

One line each: name (year, link), what it has, size, licence, verdict.

An exact check (APD 1) needs the motion made by the engine we replay in: a dataset from Unreal, PhysX or PyBullet never replays exactly in MuJoCo. So the test scenes are our own: simulated in MuJoCo, rendered realistically with a public generator (PointOdyssey's Blender code, Kubric).

- ADT (2023, arxiv.org/abs/2306.06362): real, moving Aria camera, true camera, depth, meshes, mocap object poses; no physics, no hand pose, body skeleton only in some. 3.5 TB, non-commercial; our standard test. Verdict: pick (already in use); see its section above.
- Kubric / MOVi (2022, github.com/google-research/kubric): true everything for 1 to 4 and 6, our own scene files so physics replayable; looks fake, no people. Own renders. Apache 2.0. Verdict: pick for the physics part of the loop, because it has the simulator scene.
- PointOdyssey (2023, pointodyssey.com): Blender, moving camera, true camera, depth, tracks from vertices, people; no physics values. 185 GB; sample and val already on NSCC at ~/scratch/pointodyssey. MIT. Verdict: maybe, for people and tracks; no physics.
- Dynamic Replica (2023, github.com/facebookresearch/dynamic_stereo): synthetic scanned rooms with people and animals, moving stereo camera, true depth and tracks; no physics, objects do not move by themselves. CC BY-NC. Verdict: no, adds nothing over PointOdyssey.
- Syn4D (May 2026, arXiv 2605.05207, huggingface.co/datasets/Syn4D/Syn4D): UE5, moving cameras, true camera, depth, per-vertex tracks, SMPL-X people with animals and robots; no physics; a Kubric-style sim subset (details not on the card). 3.75 TB, CC BY 4.0 (BEDLAM2 part must be fetched by us). Verdict: pick for the realistic people and all-hidden-point truth; no physics.
- Schlepp (2026, facebookresearch.github.io/schlepp, HF facebook/schlepp): people picking up, carrying, placing objects in furnished rooms; six cameras (orbit, body-follow, Aria ego), true camera, metric depth, about 20K point tracks per clip, object poses and boxes, MHR body; no meshes listed, no physics, no hand pose, motion distilled from video models so not physical. 15,614 clips, 4.7 s, size not stated, CC BY-NC 4.0, repo says work in progress. Verdict: maybe, the only one with carrying and tracks; the motion may break physics.
- Physion++ (2023, arXiv 2306.15668, dingmyu.github.io/physion_v2): ThreeDWorld, per-object mass, dynamic and static friction, elasticity, mesh, initial pose, per-frame camera matrices, collisions; cameras fixed as far as found, no people, short clips, TDW looks game-like. MIT (TDW has its own licence). Verdict: maybe, for criterion 4 on thrown and colliding objects; check camera motion.
- NVIDIA PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes (2026, huggingface.co/datasets/nvidia/...): Isaac Sim, USDA scene files replayable, mass and materials in the USD, depth, per-object velocities, camera json, 5 s at 1080p, ten scene types (dominoes, bowling, towers); fixed cameras, no people, no meshes listed, no tracks. 16.4 TB, OpenMDW 1.1 (commercial ok). Verdict: maybe, the only one with a replayable physics scene file; fixed camera is the risk (we could re-render in Isaac Sim with a moving camera).
- PhysInOne (Apr 2026, arXiv 2604.09415, vlar-group.github.io/PhysInOne.html): UE5 Chaos, 153,810 scenes, 13 views each with one moving camera that circles, depth, meshes, 3D object trajectories, material friction, density, restitution; no people, nothing moves by itself, camera intrinsics not described, licence for data not stated (assets mixed, non-commercial). About 107 TB. Verdict: maybe, best for physics values; too big, take one shard (P01 to P16).
- HOT3D (2024, arXiv 2411.19167): real, Aria head camera moving, mocap hand (MANO, UmeTrack) and object poses, scanned meshes with PBR, 833 min, 33 objects; no depth, no physics, no stated grasp periods (contacts can come from hand and object poses). Own HOT3D licence (commercial use not stated), sign-up link lasts 14 days. Verdict: maybe, the one with hand poses in real video, next to ADT.
- SynthVerse (Feb 2026, arXiv 2602.04441): Blender and Isaac, humans, articulated and deformable, ego and other views, tracks; no physics values found. 48K sequences, 5.8M frames, CC BY-NC-SA 4.0. Verdict: no, a training set.
- TrajRealm (Nov 2026, arXiv 2611.27136, purplehihi.github.io/TrajRealm): game footage and robot sims, depth, camera, 2D and 3D tracks, 10M frames; no physics, no meshes, hidden points unclear, release status unclear. CC BY-NC-ND (paper). Verdict: no.
- GameRealm (2026): not read beyond the earlier note. Verdict: no.
- PRC4D OmniGibson-Occlusion (Nov 2026, arXiv 2611.32396): simulated, metric truth, rigid couplings; benchmark release not found. Verdict: no, unverified.
- Moving6DPoSe (Sep 2026, arXiv 2609.26161): objects only, Blender throws and free falls with real subset; no people, not read beyond the abstract. Verdict: no, unless we need thrown-object 6D poses.
- SHOW3D (CVPR 2026, arXiv 2603.28760): real, mobile multi-camera rig, MANO hands and 6DoF objects with models; no physics, not read beyond the summary, release not checked. Verdict: no, HOT3D is the same kind and older.
- FORCE (2024, virtualhumans.mpi-inf.mpg.de/force): mocap of people carrying, pushing, pulling objects; no video look, no physics values per scene. Verdict: no.

Not yet checked: BEDLAM2 sim, OakInk2, ARCTIC, GRAB, H2TC throw and catch (real mocap, multi-view RGB-D), HOI4D, CARLA 0.10 and SimWorld street exports.

## Search: motion source for a synthetic person who picks up, carries and puts down a small object (2026-12-08)

How: about 20 web searches and page reads (arXiv abstract or html pages, project pages, GitHub READMEs). Mostly page-reader summaries, no paper read in full; BEDLAM2 html read to 100k of 104k characters. Not checked: licence texts themselves, CIRCLE, CORE4D, HOI4D, Text2HOI code, 2602.10659, Dex2HOI, GIRAF, the appendix of 2610.12299, EgoInteract release page.

- BEDLAM2 (2511.14394): body motion from AMASS (4643 motions, SMPL-X), MOYO, BEAT2; random hand poses from ARCTIC; no held objects ("only interacting with the ground"). Verdict: shows the field's body source is AMASS; no object answer.
- EgoInteract (2605.18214): Unity, SMPL-X agent, procedural grasp and Bezier reach with IK, object "attached to the hand" after grasp, camera rigidly on the head, simulator and data said to be released. Verdict: same style as our hand-written motion; not realistic mocap.
- GRAB (grab.is.tue.mpg.de, otaheri/GRAB): SMPL-X body, MANO hands, object pose per frame, 51 ContactDB objects, 10 subjects, 120 fps npz; register and accept a non-commercial licence. Standing at a table; no carry. Verdict: best for the grasp and lift part.
- OMOMO (2309.16237, lijiaman/omomo_release): about 10 h, 15 large objects, MIT code, Google Drive. Large objects only. Verdict: no for a cup.
- CHOIS (2312.03913, chois_release): text and object waypoints in, human and object motion out, OMOMO objects, MIT, SMPL-X models needed. Hand quality not stated. Verdict: fallback idea only.
- InterAct (2509.09555, wzyabcas/InterAct): 21.8 h unified from OMOMO, GRAB, BEHAVE, ARCTIC, ParaHome and others, human.npz and object.npz (angles, trans); unified to SMPL-H; access by form, non-commercial. Verdict: maybe, a common format for many sources.
- ParaHome (canoneod/ParaHome): SMPL-X (released 2025-01), object transformations pkl, 22 objects, per-interval text, CC BY-NC-SA 4.0, no registration. Home activities with a cup involved; no pick-up and carry label seen. Verdict: maybe.
- HUMOTO (2504.10414): Mixamo skeleton, not SMPL-X; contact the author for the full set. Verdict: no.
- TRUMANS (2403.08629, jnnan/trumans_utils): SMPL-X, 100 scenes, Google form; labels do not list pick up or carry. Verdict: no.
- PA-HOI (2508.06205): 562 sequences, 35 objects, SMPL-X fit, pick up and place on a table among examples; object pose and hands not stated. Verdict: maybe, check.
- ARCTIC: SMPL-X and MANO, articulated objects; login. Verdict: no (tabletop).
- AMASS: registration, non-commercial; walking only, no objects. Verdict: body locomotion source.
- PointOdyssey (arXiv 2307.15055): Blender generator, AMASS/EgoBody/GIMO SMPL-X motion retargeted to artist characters; no carrying. references/pointodyssey/summary.md

## Search: ready-made training data and generators for physics truth, joints, people (2026-12-08)

Question: which of our truth (meshes, poses, mass, friction, bounciness, static, joints, SMPL-X people, dense 3D tracks, moving camera, depth) a ready-made set gives, and how to generate the rest. Extends "Datasets for testing" and "Training data" above; those entries are not repeated.

How: about 11 web searches (arXiv, GitHub, Hugging Face, docs) plus page reads through a summariser (second-hand). Read: Infinigen-Articulated html (2505.10755 v3), PhyParam abstract page, Kubric GitHub README. Search snippets only: Cosmos 3 SDG-PhyxSim, PartNet-Mobility, BEHAVIOR-1K, Genesis, MuJoCo Warp, Madrona, PA-HOI, FORCE, Half-Physics, Arti4D, sim2art, PokeNet. Nothing downloaded. Not checked: licence texts, IntPhys 2, PhysBench, CLEVRER, Physion (these are question-answer sets; none seen with tracks or joints), BEDLAM2 sim code, CARLA export, clips per GPU-hour (no source states it).

Ready-made sets, new ones:
- Cosmos 3 SDG-PhyxSim (2606.02800): same set as the NVIDIA Isaac Sim card above; 76,489 runs, per-body mass, inertia, friction, restitution, density; PhysX, Replicator. Fixed cameras, no people, no joints. Verdict: physics values only.
- PhyParam-Dataset (2607.18924): 130K simulated videos with force, material, gravity, friction, restitution labels; release promised, camera and simulator not stated. Verdict: wait.
- PhyCo (2604.28169): PyBullet and Blender, friction and restitution sampled, depth, masks; camera not seen. Verdict: no, a video generation set.
- PartNet-Mobility (SAPIEN, 2003.08515): 2,346 articulated models, 46 categories, URDF with axes and limits, friction, damping, density randomised or set by hand; no video; gated access, ShapeNet terms. Verdict: the joint source for doors, drawers, hinges.
- Infinigen-Articulated (2505.10755 v3, formerly Infinigen-Sim): 18 procedural categories, revolute and prismatic joints, stiffness and damping, export to URDF, USD, MJCF; no mass, no speed numbers, no tracks; software licence not read. Verdict: generator for joints with true axes.
- BEHAVIOR-1K / OmniGibson (2403.09227): Omniverse and PhysX 5, 9,000+ annotated objects with articulation, physical properties; a simulator, no released video with tracks. Verdict: generator, heavy.
- Arti4D (2509.01708): real egocentric RGB-D, articulation labels, true camera; no mass or tracks. PokeNet (2602.02741): real, 5,500 samples, four categories, joint parameters. sim2art (2512.07698): synthetic video with moving camera, joints; test set small. Verdict: only for checking joints on real video.
- People with objects and physics: FORCE (mass and friction by weights, mocap), PA-HOI (562 sequences, weight, SMPL-X fit), Half-Physics (SMPL-X plus simulated object response, 2507.23778). No video and no tracks in any. Verdict: motion sources, not video sets.

Generators:
- Kubric (Apache 2.0): PyBullet plus Blender; masks, depth, flow, per-object truth; MOVi-E has a moving camera. No joints stated; no speed stated (the optical flow set cost about 3 CPU-years).
- Infinigen-Articulated: adds joints with true axes to Blender scenes; exports to MuJoCo, Isaac, URDF.
- ManiSkill3 / SAPIEN (2410.00425): GPU physics and rasterised rendering, up to 30,000+ FPS in benchmarked tasks, 2 to 4 times less GPU memory than others; rasterised, so game-like.
- Genesis: README claims 43 million FPS (physics only, a robot arm); one critic measures 0.29 million; no rendering benchmark found. Verdict: unproven.
- MuJoCo Warp renderer: README says millions of FPS, lower fidelity by design; Madrona gives 25K frames per second at 128x128 and 1024 views on an H100. Verdict: fast, not realistic at our size.
- Isaac Sim and Replicator (SDG-PhyxSim) and UE5 (PhysInOne, Syn4D): realistic, large, heavy.

## Search: tools to build the person-carries-a-cup clips with full truth (2026-12-08)

Question: what exists to build indoor, moving-camera clips of a person who picks up a small object, carries it and puts it down, with truth (meshes, poses, mass, friction, hold link, skeleton, camera, depth), later thousands of clips. Extends the motion-source search above; those entries are not repeated.

How: 8 web searches plus 8 page reads through a summariser (GitHub READMEs, arXiv abstract and html pages). Read: GameFactory-3A README; InterMimic and PhysHOI and SkillMimic READMEs; InterMimic html first 100k of 150k characters (appendix B, the simulation setup, not read); InterMimicGen abstract page. Search snippets only: PhysHSI, TokenHSI, MP-HOI, Uni-HOI, Dex2HOI, Hoi3DGen, EJIM, omni.anim.people and Replicator Agent docs. Not checked: OmniGrasp, HOI-PAGE, PHC-based HOI, Infinigen-Indoors humans, UnrealZoo, MetaHuman, PeopleSansPeople (2021 only, from a snippet), Genesis or ManiSkill humanoids with carrying, licence texts, object mass inside InterMimic, the Blender SMPL-X add-on.

- GameFactory-3A (OpenDCAI, Apache 2.0): a coding agent (Codex, Claude Code, Gemini CLI) turns a game brief into assets and engine code (UE5, Blender, Unity, Godot, three.js); avatars, rigs, generated motion (Puppeteer, MoMask), CG video as MP4. No physics simulator, no mass or friction, no pose truth stated. Verdict: no, a game-asset tool, not a truth generator.
- InterMimic (2502.20390, Sirui-Xu/InterMimic, MIT): one policy imitates mocap human-object motion in Isaac Gym at 30 Hz, 52-joint body with 30 hand joints; OMOMO 15 large objects plus BEHAVE, HODome, IMHD, HIMO; 98.1% success on held-out OMOMO, 56.8% with 10x object weight. Repo has Isaac Gym and Isaac Lab code, MIT, one of 17 OMOMO teachers and a student checkpoint released, rest on a TODO list; replay can record video. No cups seen; carry and put down not described; hands simplified; object mass not stated in the text read. Verdict: best physics-valid carry candidate, but only large OMOMO-type objects.
- InterMimicGen (2610.06850): humanoid robot references plus tracker, a data flywheel; simulator and code not stated. Verdict: no.
- PhysHOI (wyhuai/PhysHOI): Isaac Gym, basketball only, partly released. SkillMimic (Apache 2.0): Isaac Gym, basketball skills, pick up of a ball, data partly released. Verdict: no, ball skills.
- PhysHSI (2510.11072, InternRobotics/PhysHSI): Unitree G1 robot carries a box in Isaac Gym, code on GitHub; robot body, not SMPL-X. Verdict: no for a natural person.
- EgoInteract (2605.18214): Unity, procedural grasp, object attached to the hand, head camera, masks and action times; no mass or friction. Verdict: closest ready generator, not natural motion.
- Isaac Sim Replicator Agent (docs 5.1): YAML-set scenes, animated people, cameras; omni.anim.people is being replaced by it. Skeleton and object-pose outputs not confirmed in what was read. Verdict: possible for scaling people, hold link would be our code.
- Text-to-HOI generators 2026 (MP-HOI 2602.10659, Uni-HOI 2604.27491, Dex2HOI 2605.30444): code status not found in snippets; Dex2HOI "after acceptance". Verdict: not usable yet; CHOIS (above) is the one with released code.

## Search: recorded person plus handled objects, ready to load as a scene (2026-12-08)

Question: which datasets give a whole-body person (SMPL-X or SMPL-H, ideally hands), every handled object with mesh and per-frame pose, recorded together, so a scene is loaded and not invented. Physics values are ours. Extends the motion-source search above; its entries are not repeated except to change a verdict.

How: about 20 web searches and page fetches through a summariser (GitHub READMEs, project pages, arXiv abstract pages and one html paper), so everything is second-hand. Read in some depth: GRAB README, InterAct README, HiPHI README, InterCap html, HIMO html (dataset section), OakInk2 README, ParaHome project page, OMOMO README. Abstract page or search snippet only: ARCTIC, BEHAVE, TACO, HOI4D, TRUMANS, CHOICE, NymeriaPlus, RoboMoCap, HODome, CORE4D, HOT3D licence. Not checked: GIMO, EgoBody (from memory, no objects), licence texts, ADT body fits beyond the earlier ADT summary, 2026 sets not surfaced by the awesome-animation-datasets list (read to 100K of 130K characters).

- GRAB: SMPL-X plus MANO, per-frame object pose, ContactDB meshes (mug, banana, phone), 10 subjects, 120 fps npz, a table mesh, no room, non-commercial, register. Verdict: yes for the lift and hold part, no walking.
- InterCap (intercap.is.tue.mpg.de): SMPL-X with hands, 10 objects incl. cup and bottle, 223 RGB-D sequences, 10 subjects, objects fitted by rendering (not mocap), floor only; research use, register. Verdict: partly (small cup, but fitted not recorded, jitter noted).
- OakInk2: SMPL-X plus MANO per frame, obj_transf 4x4 per frame, scanned meshes, bimanual multi-step tasks (627 sequences), Hugging Face kelvin34501/OakInk-v2; licence not found. Verdict: partly, tabletop tasks with real object sequences; scene not described.
- ParaHome: SMPL-X (IMU suit) plus glove hands, 22 scanned objects with parts, a cup in a pour task, 207 sequences, 486 min, 38 subjects, home setting from 70 cameras, no room mesh seen. Dataset licence not found (site CC BY-SA). Verdict: yes-ish, the best small-object plus walking-around-a-home match; check the room mesh.
- HIMO: SMPL-X with fingers (gloves), 53 small household objects, 3.3K sequences, per-frame object pose, table at 74 cm, no carry or walk, no RGB; research use. Verdict: partly, small objects but tabletop only.
- OMOMO and CHOIS: SMPL-X body, no hand pose, 15 large objects (chairs, boxes, vacuum), 10 h, per-frame pose and mesh, MIT code. Verdict: yes for carrying large things, no for cups.
- HiPHI (2608.16222, HF noitomrobotics/HiPHI): 132 performers, 617.5 h with mirrors (245.7 h HOI), 40 object meshes (OBJ) with CSV pose per frame, BVH 55-joint body at 90 Hz, no SMPL and no fingers in the main set (HiPHI-Hand separate), gated, ModalityNet Open Research License. Verdict: partly, the largest, but body is BVH not SMPL-X and no hands.
- CHOICE (2412.06702): Vicon body with fingers (SMPL fit via SOMA), furniture, 12 movable objects, doors, drawers, pick and place at 20 to 200 cm, 150 sequences, 6.8 h. Release terms not found. Verdict: partly, pick and place in a furnished layout is what we want; release unchecked.
- ARCTIC: SMPL-X plus MANO, articulated objects (laptop, scissors), 2.1M frames, login. Verdict: partly, tabletop.
- BEHAVE: SMPL (no hands), 20 objects with scans, 321 sequences, 5 rooms, Kinect fits, gated. Verdict: partly, large objects, no hands.
- HODome / NeuralDome: SMPL-X (one survey says SMPL), 23 objects, 274 sequences, 10 subjects, dome. Verdict: partly, not checked further.
- TRUMANS: SMPL-X, 100 scenes (replicas of real rooms), 15 h, 20 object categories incl. bottles and laptops, Vicon; part-level object motion. Google form. Verdict: partly, the one with a whole room plus a body; small-object carry not confirmed.
- InterAct (2509.09555): one npz format (SMPL-H) over OMOMO, GRAB, BEHAVE, ARCTIC, ParaHome, InterCap, NeuralDome, IMHD, CHAIRS; ready data only for NeuralDome, IMHD, CHAIRS, OMOMO, the rest by scripts from the raw sets; 21.8 h, form, non-commercial. Verdict: yes as the loader, not as new data.
- HOI4D: egocentric, 2.4M RGB-D frames, 800 instances of 16 categories, 610 rooms, hand pose (model not named), no body. Verdict: no (no body).
- HOT3D: Aria head camera, MANO hands, 33 objects, no body. Verdict: no for body; hands and objects yes. TACO: hands and 206 objects, tool actions, CC BY 4.0, no body. Verdict: no for body.
- HUMOTO: Mixamo skeleton, 63 objects, 2.2 h. Verdict: no (not SMPL-X). CORE4D: two people carry large objects, 1K real sequences, release terms not seen. Verdict: partly, large objects.
- ADT: real rooms as digital twins, scanned meshes, mocap poses for 74 dynamic objects; wearer body skeleton only in bodysuit sequences, no hands, no SMPL. Verdict: partly, best room truth, body weak (see ADT section).
- Nymeria / NymeriaPlus (2603.18496): Xsens full body (SMPL and MHR in the plus release), plus object boxes and reconstructions in the plus release; the objects are not tracked per frame as far as read. Verdict: no for handled objects. GIMO, EgoBody: body and scene, no handled objects (from memory). Verdict: no.
- RoboMoCap (2611.10994): 200+ h, 14 people, object transport during locomotion; body model, objects and release not stated on the abstract page. Verdict: check.

## Search: trackers that use physics or forecasting to track (2026-12-09)

Question: how others make a tracker that understands physics, so forecasting helps tracking of hidden points; and how a network holds rigid physics inside it. For the redesign of docs/design.md.

How: 7 web searches (forecasting improves tracking, physics-aware 3D tracking, learned Kalman filters through occlusion, unified tracking and forecasting, learned rigid dynamics from partial points, object permanence), one abstract page. TeX read for RigidFormer, PointZero, 3DPWM (parts, see summaries); Gen-points Table 6 from the local text. Not checked: MotionForesight and WorldFlow in full, Loci-Looped, Point Dynamics as Proxy (2611.25946), PointCast (2609.28393), cited-by lists, 2026 surveys.

- Gen-points (CVPR 2026) Table 6: training the tracker to also forecast raises hidden tracking by 2.5 to 14 points in domain, under 1 point cost on seen; an out-of-domain motion prior costs a little. Verdict: the direct evidence for forecasting helping tracking. references/gen_points/summary.md
- RigidFormer (2605.09196): physics inside a network: learned accelerations, Verlet, a differentiable rigid fit, distance between bodies as input; seen-side points work, completed shapes better. Verdict: the pattern for our physics part. references/rigidformer/summary.md
- PointZero (2609.19142): whole future path at once beats step-by-step particle models; mean of samples beats regression, best of samples far better. Verdict: input to the whole-path or step-by-step question. references/pointzero/summary.md
- 3DPWM (2607.00148): complete shape first, then dynamics; longer training rollouts help. Verdict: supports feeding the shape back into the physics part. references/pcdyn/summary.md
- TrackCast (2611.37954): forecasts full-surface 3D tracks of animals, seen and unseen side; no physics, no gain to tracking shown. Verdict: no, abstract only.
- SparTrack3D (2612.01257): a Kalman-inspired spatial prior for hidden points. Verdict: already read; a law, not learned physics.
- Tracking the Unseen (2609.17427): under long occlusion a plain Kalman filter beat learned LSTM and transformer predictors on distance error. Verdict: a warning that simple laws are hard to beat on short hidden spans, as our hidden_span_fill_ladder found in free flight. Search snippet only.
- Loci-Looped (2310.10372, 2023): slot model with an inner loop that imagines dynamics while hidden. Verdict: the predict-then-correct idea in a network, old. Search snippet only.
- PersistGS (2606.03479): already listed; per-scene engine fit, not learned.

## Search: shape completion inside a tracking or 4D model (2026-12-09)

Question: should the 4D representation be a grid per frame, or one shape per body plus its motion; how a completion prior lives inside the model; how a model goes from points to objects.

How: 3 web searches (feed-forward amodal 4D with canonical shape, 4D occupancy grids against object-level, learning rigid groups from tracks), the TeX of 4DAnything (method, main table, ablations). The shape prior sections above (5 Dec) were reused. Not checked: AGT (2612.12136), RICOLA (2611.37520), SIRE (2503.07739) and the occupancy world models beyond snippets.

- 4DAnything (2612.02443): one canonical 64^3 shape plus pose and deformation per frame; SAM 3D's prior adapted with cross-frame attention. Verdict: the pattern for us. references/four_anything/summary.md
- Occupancy world models (driving: SparseWorld 2510.17482, DIO, UNO): a grid per frame is heavy, low resolution, drifts over frame-by-frame rollouts, and has no point identity. Verdict: no for point tracking. Snippets only.
- SpatialTracker (2404.04319), SIRE (2503.07739), RICOLA (2611.37520): a learned rigidity embedding groups points that move as one rigid body. Verdict: how points become bodies; SpatialTracker already read, the other two snippets only.
- AGT (2612.12136): amodal 4D for driving scenes behind occluders on the camera. Verdict: not our case, snippet only.

## Search: closest projects (2026-12-10)

Question: which projects do a large part of what we want (video to a whole scene of complete bodies plus motion, physics or forecasting inside the model, a shape prior inside a video or tracking model, real to sim from video), with code and weights. For the Closest projects list at the top.

How: 11 web searches (video to simulation-ready scenes, real to sim with rigid properties, feed-forward amodal 4D, object-centric 4D world models, Point4Cast, multi-object video to 4D, SAM 3D on video, 4DAnything release, physics-grounded 4D with occlusion, Kubric physics benchmarks), arXiv abstract pages of 4Director, COM4D, MoGe-4D, PRC4D; GitHub API and READMEs for 4DAnything, OVOW, 4RC, PhysTwin, COM4D, MoGe; Hugging Face card of 4DAnything. TeX read: COM4D method start. Not checked: PersistGS code, AGT, FIRE3D, PhysVerse, Articulat3D, 4DGS-WAM, WorldBench, Lift4D in full.

- 4DAnything (2612.02443): released: inference code (MIT) and weights (SAM Licence, needs SAM 3D Objects), 24 GB for 32 frames. Verdict: top of the list; try its shape stage on our bodies.
- COM4D (2512.05272): multi-object video to 4D on TripoSG, per-frame latents for moving objects, still camera; weights out. Verdict: close, a point-set prior inside a multi-frame model. references/com4d/summary.md
- MoGe-4D (2611.32198): dense 4D reconstruction and tracking in one model; RigIDTrack data of rigid affine bodies. Verdict: watch; a tracking rival and a data idea; code coming.
- PRC4D (2611.32396): carries occluded parts by verified physical couplings. Verdict: idea for joints with a "when". Abstract only.
- 4Director (2610.02160): complete meshes moved by one rigid pose per frame, but the poses are given to steer a video generator. Verdict: no, not reconstruction.
- FIRE3D (2609.08848), TriSplat (2605.26115): images to simulation-ready scenes, not video. Verdict: no. Snippets only.
- PhysVerse, ReconPhys, MatPhys, EgoPhys: video to physical parameters for deformable objects. Verdict: no for rigid scenes. Snippets only.
- WorldBench (2601.21282): Kubric clips testing world models on physics, from video. Verdict: maybe a test later. Snippet only.

## Search: MuJoCo-made video sets and generators (2026-12-10)

Question: has anyone released video clips, or a generator, made with MuJoCo (or MJX, MuJoCo Warp, Newton) with rendered video plus 3D tracks or per-body physics truth; and MuJoCo scenes of thrown, falling, colliding objects to check ours against (throws, masses, frictions). Extends "ready-made training data and generators for physics truth" (8 Dec).

How: 5 web searches (MuJoCo video sets with tracks, MuJoCo Warp / MJX / Newton generators with Blender, Kubric with a MuJoCo backend, measured friction and restitution of household objects), arXiv abstract pages of IPE, Delta-dynamics and Neural Voxel Dynamics, IPE's arXiv html (first 100k of 120k characters), IPE's GitHub README and project page. Not checked: Delta-dynamics and Neural Voxel Dynamics full text, MuBlE, TrajRealm's sources list, the dynamic friction set of 2510.02311.

- IPE (2612.06280, Apache-2.0 code, weights on Hugging Face nnuochen/IPE): IPE-Sim, 22,795 MuJoCo clips in RoboCasa kitchens (collision, sliding, squeeze, some with a handheld camera), 81 frames at 16 fps, per-pixel density, friction and stiffness; density 5 to 11,000 kg/m3, friction 0.08 to 0.61 in training. IPE-Real: 364 real clips with measured density, friction, stiffness. Release of either set not stated. Verdict: the closest MuJoCo-made video set, but no 3D tracks or per-body motion stated; IPE-Real and Physics 101 (weighed masses) are where to check a properties head on real video; IPE itself is a ready property prior.
- Delta-dynamics (2605.20576, CVPR 2026): about 400K MuJoCo scenes rendered with scene labels as text, up to four simple objects (search snippet); release not found. Verdict: no tracks, CLEVRER-like.
- Neural Voxel Dynamics (2606.26410): its own set of bouncing primitives in a room, five fixed cameras (snippet; the abstract does not name MuJoCo). Verdict: no.
- MuBlE: MuJoCo plus Blender for robot manipulation. physgen (GitHub): PyBullet plus Blender, physics-violation clips. Kubric forks: none swaps in MuJoCo. Verdict: no ready MuJoCo Kubric.
- TrajRealm (2611.27136): 3D tracks from game and embodied simulators; its MuJoCo parts are robot sets. Verdict: no for thrown objects.
- Measured ranges: dynamic friction of household objects on household surfaces 0.105 to 0.544 (2510.02311, spring scale); no database of restitution exists, it is a property of a pair of materials (Bounce and Learn, 1904.06827). Verdict: a check for our sampled ranges.

Answer: no one has released MuJoCo-made video with 3D tracks and per-body physics truth under a moving camera; our generator stays needed.

## Search: how synthetic tracking and 4D sets look and move like real video (2026-12-10)

Question: where the best synthetic 3D-tracking and 4D sets get their camera paths and their floors and backgrounds, and what we should use instead of Kubric's dome and our scripted cameras; it must render in Blender and load as static collision in MuJoCo, with a licence we can use.

How: looked at our previews first (mj002001, mj002002; the floor is the HDRI panorama smeared over the dome's flat bottom, the camera re-aims at one point or whips round). Then 9 web searches (Syn4D, SynthVerse, Dynamic Replica, real handheld paths replayed in synthetic scenes, RealEstate10K as a path source, Infinigen Indoors export, RoboCasa licence) and the GitHub API for RoboCasa and Infinigen licences. Search snippets and page summaries only; no paper read in full. PointOdyssey from its summary here. Not checked: Infinigen Indoors generation time, HSSD and Replica licences in their own files, Nymeria and Aria Everyday licences, InternScenes.

What they do:
- Syn4D (2605.05207, CC BY 4.0, Hugging Face): UE5 environments, Lumen lighting; designed camera paths: dolly, orbit, static. Verdict: real scenes, simple designed paths.
- SynthVerse (2602.04441, CC BY-NC-SA): indoor layouts from InternScenes, camera paths from a navigation planner (NavDP), random lighting and materials. Verdict: real rooms, robot-like paths.
- Dynamic Replica (2305.02296): Replica scans of real rooms; a path per scene "imitating a person filming with a mobile phone or AR glasses", smooth, about 1.25 m above the ground. Verdict: the closest to our target camera.
- PointOdyssey (2307.15055): outdoor paths from real videos by structure from motion (MannequinChallenge), indoor by hand, ego views from a camera on a character's head. Verdict: real paths where it can.
- Kubric MOVi-E: HDRI dome, a straight camera line looking at the centre. Verdict: what we copied, and what looks wrong once shrunk 8 times.
- RigidBench (2608.15555): photo-real BlenderKit scenes, still camera. IPE-Sim (2612.06280): MuJoCo in RoboCasa kitchens, some handheld camera.
- Older SLAM sets: InteriorNet styled random paths to look handheld; TartanAir adds vibration to imitate a handheld carrier. Verdict: synthetic shake is the fallback when no real paths exist.

Scenes that render in Blender and load in MuJoCo:
- Infinigen Indoors (BSD-3-Clause, Blender-native, photo-real procedural rooms, unlimited): full scenes export to obj and USD; MJCF only for single articulated assets, so floor and walls go in as planes and boxes and furniture as convex pieces. Generation time per room not checked. Verdict: the best fit.
- RoboCasa / RoboCasa365 (code MIT, assets CC BY 4.0, 2,500 kitchens): already MJCF with collision; rendering in Blender needs its meshes and materials exported. Verdict: the cheapest MuJoCo side, look unproven in Cycles.
- Poly Haven (CC0): HDRIs, PBR floor textures and models. Verdict: a quick fix: a real floor at real scale, the HDRI only far away.
- HSSD, Replica, 3D-FRONT: non-commercial licences (from earlier notes, not rechecked). Verdict: fallback.
- Real head paths: Aria datasets (ADT non-test sequences, Nymeria) give metric head paths at eye height; RealEstate10K paths have no scale. Our own phone walks run through step 1 (ViPE) also give metric paths. Verdict: replay real paths instead of scripting them.

## Search: training clip length and frame rate (2026-12-10)

Question: how long, and at what frame rate, trackers and 4D models train their clips, and whether they train on windows of long clips. For the length of our MuJoCo clips.

How: 2 web searches (training lengths of CoTracker3, Track-On2, TAPNext; training clip lengths and strides of 2025-2026 3D trackers and 4D models), TAPIP3D's local text (Sec. 4, appendix), our ADT summary and harness. Snippets for the rest; Track-On2's length not found.

- TAPIP3D: window 16, trained on 24-frame Kubric videos (two windows a sample) (local text, Sec. 4).
- CoTracker3: online model trained on 64-frame Kubric videos, window 16; 48 frames on smaller GPUs (supplement, repo). TAPNext notes most methods use 24-frame videos, CoTracker3 64.
- TAPNext++ (2604.10582): Kubric-1024, Kubric extended to 1024 frames, for long-sequence training (snippet).
- St4RTrack (ICCV 2025): 24 frames, stride 1 to 6, from PointOdyssey, Dynamic Replica and Kubric.
- TrackCraft3R (2605.12587): a random stride per clip (Kubric 3 to 7, Dynamic Replica 5 to 9, PointOdyssey 2 to 6).
- Point4D (2609.09145): trains on 16 to 64 frames; tests on 200 and 500 frames in 48-frame chunks.
- Sources are long: PointOdyssey clips run thousands of frames, Dynamic Replica 300 frames at 30 fps; models train on windows with a random stride.
- Our tests: ADT clips are 300 frames at 30 fps (10 s); Kubric test 24 frames at 12 fps.

Answer: 24 frames is the Kubric habit; 2026 models train on 16 to 64-frame windows cut with a random stride from long clips.

## Search: how well physics engines recreate real object motion (2026-12-10)

Question: has anyone tested how well MuJoCo and other engines replay real recorded object motion (tosses, drops, sliding, collisions), how far they drift, and which real datasets with measured 3D object motion could test our engine. Kept brief, as the user asked.

How: 7 web searches (the cube toss study, real toss and drop datasets with simulator comparisons, learned residuals on engines, DAIR datasets, Vysics, Physics 101, planar impact studies) and the DAIR datasets page. TeX read for Acosta et al. (setup, results, discussion). The rest from snippets. Not checked: Collins et al. in full, Fazeli et al. tables, the Yu et al. push data, licences of the datasets.

Studies:
- Acosta, Yang, Posa (2110.00541, RA-L 2022): real cube tosses replayed from the true start with fitted contact parameters: mean position error Drake 13.5, Bullet 14.9, MuJoCo 25.1 percent of the cube's width; inelastic impacts fine, elastic ones fail; fitted friction far from the measured one. Verdict: the memory was right; MuJoCo was the worst of three on this. references/acosta_sim_impacts/summary.md
- Collins et al. (1811.01484, 2019; 2003.01369): motion capture against MuJoCo, PyBullet, V-Rep on robot tasks; rolling objects had the largest gap; tuning the simulator narrows it. Snippets only.
- Fazeli et al. (ICRA 2017; 1710.04979; 1710.05947): six common contact models fitted to real planar impacts all fall short of a bound; learned models beat analytical ones with little data. Snippets only.
- ContactNets (2009.11193), residual point contact learners (2009.03994), SAIN (1904.06580), TossingBot (1903.11239), Simultaneous Learning of Contact and Continuous Dynamics (2310.12054): a learned model, or a learned residual on an engine, fits real tosses and throws better than the engine alone. Snippets only; nothing from 2025-2026 found on rigid tosses.
- 2026 real-to-sim work is on deformable objects (PhysTwin, MoSA 2605.22597, What a Drop Reveals 2611.34894) and fits per scene. Snippets only.

Real datasets we could replay:
- ContactNets cube tosses: 570 tosses, 10 cm cube, AprilTags at 148 Hz, on GitHub (DAIRLab/contact-nets); licence not stated; no video stated. Verdict: the standard first test for an engine against real motion.
- DAIR articulated tosses (2310.12054): over 500 real toss trajectories of an articulated object. Snippet only.
- Physics 101 (BMVC 2016): 17,408 real clips of 101 objects with measured mass and volume (ramp, spring, fall, float, bounce); video, no 3D poses. Verdict: a test of mass from video, not of 3D replay.
- Push data ("More than a million ways to be pushed", IROS 2016): planar pushes with measured poses. Not checked.
- YCB-MultiTrack (2604.10415): real RGB-D with motion-capture poses, objects leaving and re-entering view, hand-moved. Verdict: real hidden-object tracking test, no free flight.
- ADT, our own test set: real objects with motion-capture poses, mostly carried by hand.

Answer: no engine replays real tosses exactly even with fitted parameters (1.3 to 2.5 cm mean error for a 10 cm cube in the best study), and real impacts vary from toss to toss. The work that closes the gap learns from real motion, as a model or a residual on an engine.


## Search: film look baked in or added in training (2026-12-10)

Kubric MOVi-F renders a random amount of motion blur in Blender, nothing else (movi README, movi_def_worker.py --max_motion_blur); PointOdyssey's generator offers fog and random textures (README); CoTracker3's Kubric loader adds colour jitter, Gaussian blur (p 0.25), patch erase and replace at training time (kubric_movif_dataset.py), and TAPIP3D adopts the same PIPs / CoTracker3 augmentations plus cropping (paper appendix). No sensor noise, vignette or JPEG baked into these frames. Not checked: Dynamic Replica, Syn4D, SynthVerse code. Verdict: render clean with physical motion blur; noise, JPEG and colour changes as random training-time augmentation.

## Search: which pretrained weights to build the model on (2026-12-11)

Question: which pretrained weights give the model its understanding of 3D so it is not trained from scratch, and how they plug in: an image-to-3D prior per body (also split into parts with joints), or a feed-forward 3D/4D scene backbone.

How: two search agents and the model expert, about 22 web searches and 32 page reads, all through a summarising page reader (so quotes are secondhand and no TeX was read; nothing here is a summary.md yet). Parts and joints: abstracts or HTML of ArtReveal, PAct, URDF-Anything+, TENON, PhysX-Anything, PhyVGGT; READMEs of ArtReveal, PAct, PhysX-Anything; Hugging Face cards of Particulate, PhysX-Anything. Backbones: HTML of Aion, StreamTAP3D, Point4D, TrackCraft3R, the video-model 3D probe 2512.19949; READMEs or cards of VGGT-Omega, Depth Anything 3, Pi3, Pi4. Object priors: release checks by search for SAM 3D Objects training code (none found), Points-to-3D code (none found), Axolotl3D (nothing found); abstracts of OCH3R, DynaTok, Fix4D, 2604.12309. The shape-prior searches of 4, 5 and 9 Dec were reused, not repeated. Not checked: licence texts (S-Lab, FAIR Noncommercial), PAct's weight licence, VRAM of PAct and Particulate, the backbones of D4RT, SpatialTrackerV2, 4RC, Any4D, TraceAnything, MoGe-4D, Complet4R, Point4Cast, whether Aion or StreamTAP3D release code, MapAnything, the survey 2604.26509.

Parts and joints from one image:
- PAct (2602.14965, SIGGRAPH Asia 2026): one image plus a part mask to part meshes and joints (type, origin, axis, range, parent), URDF, at most 8 parts; TRELLIS stage 1 plus OmniPart stage 2 with LoRA; weights, MIT code and training code out; about 15 s an object. Verdict: the articulation head to borrow.
- ArtReveal (2611.36394): as PAct on TRELLIS and OmniPart, and corrects parts and joints when a later image shows a part opened; rest-state weights and training code out (MIT), the update step not yet. Verdict: closest to "refined by watching", watch for the update step.
- PhysX-Anything (2511.13648, CVPR 2026): one image to URDF and MJCF with scale and material, a 7B VLM plus a TRELLIS flow; weights out; minutes an object. Verdict: too slow inside a model; the only one with physics attributes.
- Particulate (2512.11798): a mesh in, parts and a kinematic tree out, about 10 s; weights CC BY 4.0. Verdict: could articulate our own completed shape.
- TENON (2612.00147): TRELLIS.2 with a part embedding per voxel, takes a one-view partial cloud, no joints, no release stated.
- URDF-Anything+ (2603.14010), PhyVGGT (2611.22244, video to parts and a hinge, feed-forward): no code found. ArtCrafter, FAMOS, sim2art, Articulat3D, FreeArtGS, ArtKit, KaiNinja, X-Part: snippets only.
- All are trained on furniture and appliances (PartNet-Mobility style); none shows a nunchuck or a held cup; none gives friction. Every released one sits on the TRELLIS structure latent. PartCrafter, OmniPart, PartPacker, PartField, P3-SAM are now baselines.

Scene backbones and the newest trackers:
- Aion (2612.15409, 9 Dec 2026): reconstruction, tracking and forecasting in one model by a full fine-tune of VGGT-Omega with a query decoder; 100K steps on 128 H100; whole clip, not streaming. TAPVid-3D ADT aligned APD 52.8 against CoTracker3 + VGGT-Omega depth 38.9, CoTracker3 + DA3 depth 31.5, SpatialTrackerV2 34.9. Release not checked. Verdict: the closest new rival; no bodies, no hidden-side shape, no physics.
- StreamTAP3D (2611.41415): strictly causal 3D tracker, frozen image encoder, 17 FPS, 9.4 GB; ADT 56.4 on its own protocol (SpatialTrackerV2 67.2 there).
- Point4D (2609.09145): Depth Anything 3 encoder fine-tuned at 0.1 of the rate, 8 H100. TrackCraft3R (2605.12587): Wan 2.1 with a LoRA; ADT 0.951 with DA3 point maps against 0.769 with ViPE. Pi4 (2611.23144): Pi3 geometry frozen plus a motion decoder, CC BY-NC.
- Numbers do not line up across papers (SpatialTrackerV2 on ADT is 67.2 in one table and 34.9 in another).
- VGGT-Omega: gated, FAIR non-commercial, fine-tune code out, 6 GB for a frame to 43 GB for 500 on an A100. Depth Anything 3: open, small ones Apache, a streaming variant. Pi3: BSD code, CC BY-NC weights.
- Probe (2512.19949): frozen Wan 2.1 features hold more global 3D than DINOv2 (point error 1.05 against 2.81); dynamic scenes and occlusion not tested.

Object priors, release check: no training code for SAM 3D Objects, no code for Points-to-3D or Axolotl3D. OCH3R (2605.13018): one image to per-object pose and Gaussians, no code. DynaTok (2606.12189): partial point-cloud sequences to complete 4D tokens, release not stated. Fix4D (2611.41273): a video autoencoder's latent refines 4D tracks. 2604.12309: a 3D generator's latents fed to a video model by cross-attention.

## Search: who is best at 3D point tracking on real video, and what papers report on (2026-12-11)

Question: who is best today at 3D point tracking on real video with estimated depth, with what numbers; and which benchmarks, metrics and protocol the 2026 papers use.

How: two web searches for TAPVid-3D papers of 2026 (a third for December 2026 found nothing new), then the TeX source of 9 papers from arxiv.org/src, tables read directly: SparTrack3D 2612.01257, WASO 2612.12897, Aion 2612.15409, StreamTAP3D 2611.41415, ReLift 2610.42136, ARROW 2610.01314, TrackEverything 2609.30222, the state-space tracker 2609.34035, SpatialTrackerV2 2507.12462. Tables and protocol paragraphs only, no full reads. Not checked: any code release (only what the papers say), D4RT's own paper (its numbers are as copied by ARROW and Aion), Track4World, TrackCraft3R, CoWTracker, FST, L4P, V-DPM, Any4D, whether SparTrack3D and TrackEverything use true intrinsics, which split Aion uses.

All numbers below: official depth-scaled thresholds, one median scale per clip, visible points, AJ / APD.

| method | date | geometry | split, length | ADT | average | hidden scored | code |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SparTrack3D | 2026-12 | VGGT-Omega | full, full length | 41.6 / 51.9 | 28.2 / 38.1 | yes, APD 23.2 | no |
| TAPIP3D | 2025-04 | VGGT-Omega (SparTrack3D's run) | full, full length | 37.2 / 48.5 | 25.8 / 36.1 | 18.4 in SparTrack3D's run | yes |
| TrackEverything | 2026-09 | VGGT-Omega (SparTrack3D's run) | full, full length | 38.2 / 48.3 | 25.4 / 34.9 | 21.1 in SparTrack3D's run | promised |
| WASO | 2026-12 | MoGe-3, scale fixed per frame | full, full length | 29.9 / 40.0 | 23.2 / 33.0 | no | not checked |
| SpatialTrackerV2 | 2025-07 | its own | full, full length | 24.6 / 34.7 | 21.2 / 31.0 | no | yes |
| TAPIP3D | 2025-04 | MegaSaM | full, full length | 23.5 / 32.8 | 18.8 / 27.4 | no | yes |
| ARROW | 2026-10 | its own (DA3-Giant), no true intrinsics | minival | 36.0 / 47.3 | 24.8 / 34.1 | no | paper says yes |
| WASO | 2026-12 | MoGe-3 | minival | 29.5 / 39.4 | 22.3 / 31.8 | no | not checked |
| TrackEverything | 2026-09 | VGGT-Omega | minival, full length, APD only | 40.0 | 31.2 | no | promised |
| D4RT | 2026 | its own | 48 frames | 24.0 / 31.9 | 21.2 / 28.3 | no | no |
| Aion | 2026-12 | its own (VGGT-Omega fine-tuned), RGB only, no true intrinsics | full length, split not found | 42.3 / 52.8 | not given (DriveTrack 20.9 / 28.8, PStudio 15.7 / 22.5) | no | no link |

What compares with what:
- Rows 1 to 3 are one table (SparTrack3D's) and compare. Rows 4 to 6 are the papers' own numbers on the full split and compare with each other, and with rows 1 to 3 only as "another geometry".
- Minival rows compare loosely with each other (ARROW has no true intrinsics; TrackEverything scores only from the query frame on in WASO's copy).
- Aion's table is its own world: its TrackEverything + VGGT-Omega is 35.8 APD on ADT and 3.4 on PStudio, against 48.3 and 29.1 in SparTrack3D's table. So Aion 52.8 and SparTrack3D 51.9 on ADT cannot be ranked against each other.
- WorldTrack numbers (StreamTAP3D 58.2, ReLift 94.1 on ADT under Sim(3)) are another benchmark and scale.
- The state-space paper's re-runs (SpatialTrackerV2 AJ 1.8) are not usable.

Findings:
- No single best. On the full split it is SparTrack3D (no code). On minival ARROW. On ADT alone Aion and SparTrack3D are both near 52 APD under protocols that do not match. SpatialTrackerV2 is no longer best.
- The geometry moves the number more than the tracker: TAPIP3D on ADT is 32.8 APD with MegaSaM and 48.5 with VGGT-Omega; SparTrack3D's average is 28.7 with MegaSaM and 38.1 with VGGT-Omega; on Dynamic Replica TAPIP3D is 72.3 with true geometry and 30.3 with VGGT-Omega. With the same VGGT-Omega geometry, five trackers sit within about 4 APD.
- What the 8 papers of 2026 report: TAPVid-3D in 6 (SparTrack3D, WASO, Aion, ARROW, TrackEverything, state-space); WorldTrack in 3 (ReLift, StreamTAP3D, ARROW); Dynamic Replica or PointOdyssey on their own in 3. APD in 8, AJ in 8 (two only in the supplement), OA in 6. One median scale per clip in at least 5; Sim(3) as the main number only in ReLift. VGGT-Omega as the geometry handed to trackers in 4 (SparTrack3D, TrackEverything, ReLift, Aion's baselines). Hidden points scored in 2 (SparTrack3D, ReLift). Split and length are not settled: full split at full length in 2, minival in 4, 48 frames as a second column in 2.

The rival on what we should report: ADT alone does not match any paper's average row, so run all three minival subsets; add the 48-frame column; a second geometry (MegaSaM) so a gain is not read as a geometry gain; say true or estimated intrinsics on every row; first reproduce TAPIP3D's own published number before trusting our re-run, and add one 2026 leader; hidden APD compares with SparTrack3D only on its split, length and geometry; skip WorldTrack for now.

## Search: 3D knowledge inside the one video model, whole scene, no per-object pass (2026-12-12)

Question: how the knowledge of whole shapes can live in the model that watches the video, with no cut-out per object and no pass before it: scene-level or video completion priors whose backbone could be the start, or a form our own network can output.

How: the searches of 5, 9 and 11 Dec reused (references/README.md rows, 4DAnything and COM4D summaries); 3 web searches (feed-forward amodal scene reconstruction from video without masks; layered ray or layered depth point maps and a video extension; Complet4R code release); TeX read for LaRI (2504.18424), World Tracing (2606.13652), VolFill (2605.31466); GitHub READMEs of haoz19/world-tracing and ruili3/lari through the GitHub API. Not checked: DualPM, LaDi, NOVA3R, LucidLyra, VG3R, AGT, DynaTok; LaRI's scene tables in full; any licence text beyond the badge or the missing file.

- LaRI: whole frame, one pass, regression of every pixel's ray crossings; ViT-L from MoGe, 16K objects, 4 A100; near TRELLIS on GSO; all released. Verdict: the form for a shape head inside our network. references/lari/summary.md
- World Tracing: the same form by diffusion, with a video model; 1.7B, 64 H100, inference only, no-derivatives, the video model needs a mask. Verdict: not a start; a teacher at most. references/layered_geometry/summary.md
- VolFill: frozen MoGe-2 features beat VGGT and DINOv2 for filling hidden scene geometry. Verdict: which frozen features to add if DINOv3 is not enough. references/volfill/summary.md
- Complet4R (2603.27300): still no code; it completes only parts seen in other frames.
- Found nothing released that does whole scene, video, moving things and never-seen sides without object masks.

## Search: knowing when a shape is sure enough to imagine (2026-12-12)

Question: how others decide that enough of an object has been seen to complete its shape, e.g. by disagreement between samples of a generator.

How: one web search, result snippets only, nothing read. Not checked: any of the papers below in full; active-reconstruction and next-best-view work beyond the first page.

- Variance across about ten samples of a generator used as an uncertainty map (a 2026 posterior-sampling paper, arXiv 2605.10830) and in grasping (arXiv 2504.16183, shape completion uncertainty). Verdict: sample disagreement as "not sure yet" is a known measure, not a tested one for us.
- 3D ShapeNets (arXiv 1406.5670): picks the next view by how much it would reduce uncertainty over completion samples. Pred-NBV (arXiv 2304.11465): prediction-guided next view.
- Found no paper with a rule for when to complete, in a video model that tracks.

## Search: successors of FoundationPose and render-and-compare tracking; benchmark leaders (2026-12-12)

Question: what since 2024 builds on FoundationPose or tracks by render and compare, and which of these each does: (a) many objects in one pass, (b) no mask given, (c) shape imagined instead of a given mesh, (d) objects kept through hiding, or physics or motion used, (e) whole scene, video, toward a world model. Then the benchmarks these papers use and their best methods, with credibility (paper, code, venue) and speed.

How: about 12 web searches; the BOP leaderboards and method pages; the BOP 2024 report (2504.02812); arXiv abstracts; TeX read for Point2Pose (method, results, runtime), and the results tables and runtime of GRC-Pose and ProxyPose. Not checked: MOTPose, Moving6DPoSe, Support2Sim, Mesh4D, FIRE3D; any code run; GRC-Pose's code link; ProxyPose's numbers in detail.

Benchmarks:
- BOP has no tracking task. Its tasks are single-image 6D localization or detection with a model (seen or unseen objects) and model-free detection on BOP-H3 after onboarding from a short video.
- BOP Classic-Core, unseen, RGB-D, AR: SHARP-test 0.871 (3.5 s, no paper or code), CIPE-6D++ 0.852 (36 s, no paper or code; an ensemble around the FoundationPose refiner and scorer), WAPR.v2 0.845 (50 s, ECCV 2026, code out), FreeZeV2.2 0.833 (22 s, ECCV 2024). The credible leaders are slow ensembles built on the FoundationPose scorer.
- BOP-H3 model-free, APH3: X0 0.508 (no paper or code), NovaSplat 0.495 (25.6 s, WACV 2027, code out; 3DGS onboarding from a phone video).
- Tracking sets (YCB-Video, YCBInEOAT, HO3D): FoundationPose with CAD still leads (HO3D 97.16 / 93.40 ADD-S / ADD as run by Point2Pose; YCBInEOAT 96.0 / 92.5). Nothing found beats it with the same inputs. HOT3D is where newer prior-free work wins (GRC-Pose).

Works, against (a) to (e):
- Point2Pose (2604.10415, ECCV 2026, code): (a) partly, (d) through long 2D tracks; needs clicks and SAM2, TSDF shape only of what is seen; 2 to 10 Hz. references/point2pose/summary.md
- GRC-Pose (2609.39116, preprint): (c) shape from SAM 3D, RGB only with VGGT-Omega depth, SAM3 masks per object, sequence-level offline. HOT3D avg AR 34.0 (FoundationPose with SAM3D mesh 3.4, Dynhor 31.9); YCBInEOAT ADD / ADD-S 41.2 / 67.0 (FoundationPose 43.1 / 67.2). About 3.3 s per frame on 4 A100.
- ProxyPose (2607.06555, preprint): a LoRA video diffusion model turns one marked pixel into a proxy polyhedron video; RGB only, no mask, mesh or depth; (b) partly, one object per query, clips bounded by the video model. Reports ATE and ARE, not ADD.
- UniPR (2603.19616, CVPR 2026): stereo, all objects in one pass with object queries, pose, scale and shape; (a), (b), (c); single frame; about 100x faster than per-object methods.
- RoPT (2610.28962): kinematic factor graph forecasts pose through hiding and re-localizes; (d).
- RRTrack (2607.23669, code out): video object memory, 6D check, DINOv2 recovery, 55 FPS; (d); gains shown on its own synthetic set.
- TwinTrack (ICRA 2026): contact physics in a real-to-sim twin fused with a visual tracker, unknown objects, real time; (d) with physics.
- Physics-constrained Real2Sim (2602.12633, RA-L 2026): differentiable rigid-body simulation refines poses, mass and friction; (d), (e) partly.
- Agentic Real2Sim (2607.19190) and OVOW (ECCV 2026): VLM-driven chains of SAM3, image-to-3D and FoundationPose into a simulatable scene; (b), (c), (e) as pipelines, one object at a time.
- Any6D (CVPR 2025, code), UA-Pose (CVPR 2025), 6DOPE-GS (2412): (c) from one anchor image or online completion; masks needed.
- Also seen: Event6D (CVPR 2026, event camera, over 120 FPS); MyFoundationPose (a thesis repo, SAM 3D mesh plus FoundationPose, about 33 fps).

Verdict: found nothing that does (a) to (e) in one learned network. The parts exist apart: all objects at once with no mask and a shape (UniPR, single frame), several objects through hiding (Point2Pose, pipeline), generated shapes (GRC-Pose), physics through hiding (TwinTrack, RoPT), whole scene to a simulator (OVOW, Agentic Real2Sim, pipelines).

## Check: fast BOP Classic-Core entries that can track instead of FoundationPose (2026-12-12)

Question: of the BOP Classic-Core unseen entries under 2 s per image with paper and code, which can follow an object frame to frame from the last pose, whose refiner they use, and what is released.

How: the leaderboard page; the WAPR repo cloned (references/wapr/repo/, README, wapr/tracking.py, licences). Not checked: the WAPR paper's TeX; Co-op's code; any run.

- Under 2 s, AR: WAPR.v2.1 (MUSE) 0.806 at 0.72 s; FRTPose-WAPR.v2 (MUSE) 0.801 at 0.83 s (same work, trains a net per object); Co-op 0.759 at 0.77 s; SAM-6D about 0.66 at 1.3 s; everything else under 0.6.
- WAPR: its own networks (WAPR, trained up to 90 deg off; SAPR for small corrections; WBPS scorer), trained on their SA6D set. FoundationPose appears only as a comparison. wapr/tracking.py track_many_categories_many_instances: per frame, from the previous pose and a region-propagated centre, WAPR then SAPR give six candidates, WBPS picks; mask-free net, many objects batched; no re-detection inside the loop. Needs RGB-D and a metric mesh. Code LGPL-2.1; the four weights CC-BY-ND-4.0; no training code seen. Speed: 88 to 90 instances per second for full estimation (12 hypotheses) on an RTX 5090 with TensorRT FP16; no tracking time given, but a tracking step is lighter (6 candidates). Their own demo: YCBInEOAT mustard at stride 32, 100% ADD recall against FoundationPose's 68.2%, one sequence only.

## Check: every work in the top 22 of BOP Classic-Core unseen, for tracking (2026-12-12)

Question: for each work in the top 22 (grouped), paper and code, whether it can follow an object from the last pose, whose refiner, weights released. Per-image time is for estimation from scratch with many hypotheses; a tracking step is far cheaper.

How: the leaderboard and each work's method_info page; GitHub for code (gh search). Not checked: the WAPR paper TeX; papers of the no-paper entries (none found).

- SHARP-test (1): "SHARP w/ visibility mask", RTX 4090; no paper, code, refiner or training stated.
- CIPE-6D++ (2, 3): no paper or code; an ensemble verified by WAPR and FoundationPose's refiner and scorer.
- WAPR v2, v2.1 (4, 12, 17, 22): ECCV 2026, arXiv 2610.09535; code and weights out (LGPL, CC-BY-ND); its own refiners and scorer; tracking loop from the last pose in wapr/tracking.py.
- FRTPose-WAPR, FRTPose.v1, FRTPose (5 to 8, 11, 14 to 16, 18, 20, 21): same group; a ResNet34 trained per object (about 4.5 min on an H100) predicts surface coordinates, PnP, then a modified FoundationPose refiner (older versions) or WAPR (newer). No paper; github WangYuLin-SEU/FRTPose holds only "under review". Per-object training does not fit unseen objects in a video.
- FreeZe V2, 2.1, 2.2 (9, 13, 19): ECCV 2024 paper; no code (the github repo is only its website); training-free RANSAC plus ICP; no learned refiner. ICP from the last pose could track, but nothing released.
- SRTP-FoundationPose-Unseen (10): no paper or code; FoundationPose's own weights with 252 hypotheses.
Verdict: WAPR is the only work in the top 22 with paper, code, weights, its own refiner and a tracking loop.

## Check: 2025-26 object pose trackers whose weights download now (2026-12-12)

Question: since WAPR's weights are private (huggingface.co/SEU-WYL/WAPR answers 401, checked), which 2025-2026 method that follows a known object's pose frame to frame has weights that download now, and does any beat FoundationPose on YCB-Video, YCBInEOAT or HO3D.

How: two sonnet agents in parallel, links checked with curl (status only, nothing downloaded); web and gh searches. Not checked: the papers in full; any run.

- No released weights of their own: GRC-Pose, RRTrack ("being prepared"), UA-Pose ("soon"), 6DOPE-GS (code 404), Co-op, FRTPose ("under review"; the third-party repo Fritingo/6d-pose expects local WAPR weights, hosts none), V-HOP, the tool-tracking paper 2611.36594, 2610.11815.
- Reuse FoundationPose's weights: Any6D, RGBTrack, Event6D (its refiner starts from FoundationPose's).
- Weights out but not trackers: PicoPose (BOP estimator, Drive link 200).
- No learned weights: Point2Pose (point tracker plus solver); 2607.23468 (ICG+ based, repo only a README).
- Numbers against FoundationPose with CAD, same tables: 2607.23468 YCB-Video ADD 95.0 vs 96.0, YCBInEOAT 93.14 vs 93.09 (level); 2610.11815 YCB-Video ADD-S 98.2 vs 98.0, YCBInEOAT 94.4 vs 96.4, HO3D 96.4 vs 97.0, 10 fps vs 22.9; GRC-Pose with metric CAD on YCBInEOAT ADD 92.5 vs 84.5 as run by them (FoundationPose's own paper gives 93.1).
Verdict: nothing from 2025-26 with weights out beats FoundationPose at tracking; those that run are FoundationPose's refiner again.

## Check: model-free pose, BOP leaderboards and trackers we can run (2026-12-12)

Question: no full mesh given. BOP's model-free leaderboards and model-free trackers of 2024-26: paper, code, weights that download now, whether it follows an object frame to frame, what it needs instead of a mesh, speed.

How: two sonnet agents in parallel; the BOP-H3 model-free pages and method_info pages; repos; weight links checked with curl (status only). Not checked: any run; BOP's dynamic-onboarding description; the Point2Pose YCBInEOAT table was re-read from our own TeX read (earlier entry).

BOP model-free: only on BOP-H3 (HOT3D, HOPEv2, HANDAL), 6D detection and 2D detection, onboarding from static or dynamic videos in under 5 min on 1 GPU; no tracking task.
- 6D detection, AP: X0 0.508 (40 s, no paper or code); NovaSplat 0.495 (25.6 s, WACV 2027, MIT code, trains no weights, needs DINOv3 and YOLOE, both 200; 3DGS from the onboarding video; its refiner takes a start pose); GFreeDet2 0.466 (ICRA 2026, code, refiner is GoTrack on a gsplat renderer, which tracks, but GoTrack's weights are not public: facebook/gotrack 401); OPFormer, NeMO-Pose lower, no code.
- FoundationPose model-free, Any6D, GRC-Pose, BundleSDF, UA-Pose: not on these boards.

Model-free trackers:
- FoundationPose model-free: a few posed reference views, a neural object field trained in seconds; weights 200; tracks at about 32 Hz. No model-free tracking numbers in its paper.
- BundleSDF (2023): video plus first-frame mask; weights 200; 0.8 to 2.1 s per frame. HO3D ADD-S / ADD 93.3 / 87.4 (Point2Pose's run).
- Point2Pose (ECCV 2026): video, a few clicked points, SAM2; no weights of its own (SAM2 200); 2 to 10 Hz in its paper; HO3D 94.6 / 80.8, YCBInEOAT 92.7 / 85.1, many objects, recovers after full hiding.
- ProxyPose (2607.06555): video plus one pixel, RGB only, no mask or depth; weights 200 (LoRA on Wan2.1 14B or 1.3B); about 5.5 min per clip on an H100. HO3D ATE 15 to 19 mm, ARE 4 to 5 deg against BundleSDF 23 mm / 14 deg and FoundationPose 25 mm / 15 deg in its table.
- Any6D: one anchor image, per-frame estimator, reuses FoundationPose's weights; fails at tracking in ProxyPose's table.
- Not runnable: UA-Pose (code not out), GRC-Pose (no repo), 6DOPE-GS (no code; HO3D 95.1 / 84.3, 0.23 s per frame), GTR, GSGTrack.
- No 2025-26 benchmark built for model-free tracking, apart from each paper's own (YCBMultiTrack, GTR3D).

## Check: trackers that beat FoundationPose on large inter-frame motion (2026-12-13)

Question: FoundationPose fails on Kubric frames where an object moves over 20 cm between frames (its refiner is trained on 2 cm / 20 deg). Which 2025-2026 trackers or estimators beat it there, with numbers, inputs, speed, weights and licence; and the standard fixes we could add.

How: two sonnet agents in parallel (web, arXiv, gh); DynamicPose TeX and RoPT's experiments TeX read by me; WAPR repo pulled (no change since 21 Nov) and its weight link checked with curl (still 401). Not checked: any run; RRTrack's and GoTrack's papers in full; Co-op beyond its abstract and table.

- RoPT (2610.28962, sec/4_experiments.tex, tab:ycbineoat-cmp): YCBInEOAT with frames skipped, ADD/ADD-S. 1x: FoundationPose 92.0/95.2, RoPT 92.0/95.1. 8x (12.4 mm / 3.5 deg per frame): 57.2/61.4 vs 91.6/95.1. 16x (23.2 mm / 5.8 deg): 38.9/42.0 vs 90.9/94.6; FoundationPose++ 67.4/79.6. Ablation (tab:ablation): the factor graph gives most of it (16x 81.8), MASt3R recovery the rest. 53.7 vs 23.3 ms. Code not out.
- DynamicPose (2508.11950): own Isaac Sim test, ADD-S/ADD 88.9/75.8 vs FoundationPose 17.1/16.0, SRT3D 19.7/6.7. Says FoundationPose fails from "invalid region initialization" and that "large inter-frame rotations exceed the processing capabilities of the refinement network" (Sec. 4.1). Code out, GPL-3.0.
- RRTrack (2607.23669): fast-motion Isaac ADD-S AR 73.5 vs 44.2; drone 81.7 vs 9.2; 55 FPS; repo up, code "will be released".
- WAPR: own refiner trained to 90 deg; weights still 401. README: "A 2D region may still initialize translation at a large frame stride"; the tracking code leaves start, association and recovery to the caller.
- RGBTrack (2506.17119), GearTrack (2409.19986), FoundationPose++: 2D tracker or mask for x,y, depth for z, Kalman on rotation, re-registration on loss.
- GoTrack (2506.07155), Co-op (2503.17731): flow-based refiners, no fast-motion test, no weights we can get.
- NVlabs/FoundationPose issues #136 (threshold the score to detect loss), #103 (dropped frames break tracking).
- Not found: any paper that retrains FoundationPose's own refiner on larger perturbations. Moving6DPoSe is a dataset without FoundationPose numbers.

Verdict: the gains all come from what goes around a frozen FoundationPose (start pose from a 2D track and depth plus a motion prior, several rotation candidates, loss check and re-registration), except WAPR, whose weights are not out. The largest motion tested in RoPT (16x, 23 mm / 6 deg per frame) is far below our 20 to 70 cm frames; DynamicPose's frame rate, so its motion per frame, not checked.

## Search: an existing model for design B, slots with a rigid pose per frame and point membership (2026-12-13)

Question: is there a model (2021-2026) that takes video with depth and camera, has a fixed set of object queries (no masks in, true objects only as training targets), and gives per query an object flag, a rigid 6-DoF pose per frame and which query each point belongs to; trained on Kubric, scored as a 3D tracker; objects entering later.

How: four Sonnet agents in parallel (slot models on MOVi; rigid scene flow and motion segmentation; DETR query trackers and multi-object 6D pose; object-level 4D), web and arXiv search, GitHub API. TeX fetched for sm4rt, mose3, ricola, sire, raft3d, motpose, poet, motr, pftrack, savipp, unislot, opple, dynavol. SM4RT and MoSE3 method and main tables checked in the TeX by the papers agent; repos and licences checked on GitHub.

Found:
- None does all of it. Closest: SM4RT (2607.22534): N learned motion tokens, each a twist per frame, plus sparse per-pixel weights; Kubric first; TAPVid-3D minival ADT APD 40.6; train.py and weights, CC BY-NC. Lacks given depth, late entry, objectness, object labels.
- MoSE3 (2610.03716): per-pixel SE(3) by a differentiable Horn fit weighted by a rigidity embedding; objects by HDBSCAN after; Art-Kubric data with per-object SE(3); inference only.
- RICOLA (2611.37520): K = 10 slots group given 3D tracks, self-supervised, no pose head.
- MOTPose (2403.09309): DETR queries with an object flag and 6D pose per frame, Hungarian matching; RGB, class-specific, no identity; no code.
- MOTR, PF-Track: track queries plus detect queries for births; 2D boxes, or 3D boxes with yaw.
- Slot models on MOVi (SAVi++, UniSlot): masks, active flags, no 3D pose.
- Per-video fits with rigid motions and membership: DynMF2, 4D Primitive-Mache, OVOW, PRC4D (abstracts only).

Not checked: VITA, Mask2Former-VIS, SeqFormer, DVIS, GenVIS, CTVIS (2D masks); MOTRv2, MeMOTR, CO-MOT, TrackFormer, MUTR3D, Sparse4D v3, 3DMOTFormer; OSRT, DyMON, uOCF, Neural Assets, DORSal, VideoSAUR, SOLV; Gojcic 2021, Multi-Body Neural Scene Flow, MultiBodySync beyond snippets; SM4RT appendix and code; MoSE3 speed; SM4RT's Kubric-Rigid table re-read.

## Search: closest projects, slots and newest trackers (2026-12-13)

Question: new projects close to ours since 10 Dec: per-object rigid-motion slots or queries for 4D tracking (with reference points or local attention), object-centric 4D from monocular video with physics, 3D trackers beating TAPIP3D or SpatialTracker, shape completion from video, and new code and weights. Asked because global slots do not learn to follow objects.

How: 10 web searches (object-centric rigid queries for 3D tracking; new TAPVid-3D leaders; monocular video to physics; slot attention with SE(3) on Kubric; DETR-style 6DoF pose tracking with reference points; video to simulation-ready scenes; dense world-centric tracking; video shape completion and 3D-Fixer follow-ups; Aion code); arXiv API sorted by date for point tracking 3D, object-centric 4D, physics plus monocular rigid, shape completion video, slot rigid, amodal video, object permanence, Kubric rigid, TAPVid-3D; abstracts of 19 new ids; GitHub API for PhysCoder, MoGe, SM4RT, 3D-Fixer, OVOW, iSEE, TrackOpt, and repo searches for Aion, Point4Cast, Complet4R, MoGe-4D, 4RROW. TeX read: 4RROW (method, VIS results), TrackOpt (method, main and static-moving tables), iSEE (method, table heads), MoCA4D (dynamic branch, MOVi-F table).

- MoCA4D (2611.34370): per-object queries, each given its box and previous 3D centre plus RoI tokens from its own region, output rotation and a move at the previous centre per frame; MOVi-F causal EPE 0.219 beats offline SM4RT 0.233. Verdict: the closest answer to slots not following objects: give each query its location. references/moca4d/summary.md
- 4RROW (2612.01686): 64 instance queries inside a DINOv3 video backbone, Hungarian matched, points pick a query; TAPVid-3D AJ 22.5. Verdict: nearest form of our slots, identity only; suggests a membership loss first. references/4rrow/summary.md
- iSEE (2610.01201): slot attention logit = appearance term + position term; a walker carries hidden slots; code MIT. Verdict: the local-attention idea for slots. references/isee/summary.md
- TrackOpt (2612.04828): rigid fit per SAM3 group after any tracker; ADT moving points APD 17.7 against static 46.5; rigid fit adds 0.4 on moving. Verdict: reference numbers for our moving rows. references/trackopt/summary.md
- PhysCoder (2612.16566): agent-written fitting from video to rigid simulation, code MIT. Verdict: a real-to-sim rival, per video. Abstract only.
- MemWin (2612.10626): interpolated true tracks from 32 frames score APD 0.92 or more. Verdict: check our test clips need dense motion. Abstract only.
- Who Moved? (2611.40498): feed-forward 4D cameras absorb a dominant mover's motion. Verdict: check ViPE cameras on clips with a big moving object. Abstract only.
- Track4D, JtT, TrajVG, EDMTracker, MoDiR, Harness4D, LaGSplat, WROP, Fast Spatial Tracking with VGGT: rows only, abstracts or snippets.
- Code: MoGe-4D still not out (utils3d_moge4d package appeared 10 Dec); no repo found for Aion, Point4Cast, Complet4R, 4RROW; TrackOpt code on acceptance.
- Found no new shape completion from video beyond what is listed (AmodalMate 2612.10420 is single-image assembly parts, no).

Not checked: MoCA4D supplement; 4RROW's TAPVid-3D split and length; Δynamics, SimuScene, CP4D, Art2Sim, MonoPhysics beyond snippets; cited-by lists of SM4RT and MoSE3; CVPR 2027 submissions not on arXiv.

## Search: ready-made models for every object's pose over time (2026-12-13)

Question: given a video from one moving camera, is there a model that outputs how each object moves (its pose over time), wider than the TAPVid-3D leaderboard? Asked because FoundationPose fine-tuned reaches moving seen APD 0.83 with true shapes but fails over 20 cm a frame, and our slot model did not learn to follow objects.

How: web and arXiv searches over BOP 2024-26, robotics and AR 6D tracking, image or video to 3D objects with layout, 4D reconstruction with rigid objects, real-to-sim pipelines; then two open searches with only the core question (one on orientation and relative pose models, point tracks to rigid motion, thrown objects). TeX read: WildTrack3D, OVOW.

Found:
- No single released model does it. Every working system is a chain: SAM 3 masks every frame, a mesh from image-to-3D (SAM 3D, Hi3DGen, TRELLIS), FoundationPose with re-registration (OVOW, Agentic Real2Sim, VidAct, GRC-Pose, WildTrack3D's labels).
- OVOW (2606.31388): that chain, runnable, MIT plus non-commercial parts, 40 GB, no pose score. references/ovow/summary.md
- WildTrack3D (2612.12963): learned many-object 3D boxes on SAM 3.1 masks plus depth, start from median depth in the mask; not released. references/wildtrack3d/summary.md
- MoSE3 (2610.03716): per-pixel SE(3) and grouping, RGB only, no masks, weights BSD-3; HO3D rotation error 17.96 deg vs SpatialTrackerV2 32.56.
- DynamicPose (2508.11950), already listed: FoundationPose plus a 2D box tracker and median depth for the start, Kalman on rotation; ADD-S 88.9 vs 17.1 on fast objects; code GPL-3.0. The one fix aimed at fast motion.
- Orient Anything V2 (2601.05573): orientation and relative rotation from images, weights out; median 6 to 8 deg on small turns, too coarse per frame.
- BOP 2025 has no video task; BOP 2026 adds BOP-Refer (grounding). No leaderboard scores tracking.
- No 6D tracker of thrown objects with numbers found; WildTrack3D caps speeds, OVOW names motion blur as a limit.
- Verdict, ranked: 1. the OVOW chain (SAM 3 masks every frame give FoundationPose its start, the DynamicPose idea), the first reference to run; 2. MoSE3 as a mask-free motion baseline on Kubric val; 3. WildTrack3D (not out) or SM4RT (CC BY-NC) as the learned many-object routes. The common thread: a per-frame 2D mask from a video segmenter anchors each object, which our slot model lacked.

Not checked: OPT-Pose, MonoTracker, YOPO, Beyond Templates, RoPT, Moving6DPoSe, PoseStreamer, VidAct, ObjectForesight, Do as I Do, SimToolReal beyond snippets; SIRE, Flow4R, Dynamic Point Maps as track-to-rigid routes; Orient Anything V2's 6D benchmarks; any run on our clips.

## Check: standard parts of the tracker (13 Dec 2026)

Question: for each part of genpoint3d/model/tracker (object queries and start, predict then update, wide read, window crop, memory matching, pose heads, membership and mask, losses, gradient through time), how do the best models with code do it?

How: four Sonnet agents cloned and skimmed core code (model, head, loss, train config), no runs: SAM 2 and SAM 3 (facebookresearch), YOLO26 (ultralytics) and D-FINE, MOTR and MOTIP, CoTracker3, plus TAPIP3D and FoundationPose already cloned. Leaderboards checked only briefly.

Found: summaries in sam2/, sam3/, yolo26/, dfine/, motr/, motip/, cotracker3/, and "From the code" sections in tapip3d/ and foundationpose/. Common practice: features from a full-frame CNN, then sampled; reference coordinates detached between steps, hidden state not; short clips (2 to 8) or truncated windows; grad clip 0.1 to 10; lr decay.

Not checked: DEIMv2 or newer DETR detectors, MATR (2509.21715) code, SAM 3 tracker training config (not released), FoundationPose loss code (not in the repo).

## Training guides: design-stage runs against the final run (13 Dec 2026)

Question: what do trusted guides say about training during design (short runs compared mid-run) against the final run, for example LR decay?
How: the user gave Karpathy's post (karpathy.github.io/2019/04/25/recipe/), which we read whole. We cloned Google's tuning_playbook and read its README. A sonnet agent read Hugging Face's Smol Training Playbook from the Space's article.mdx. For a newer guide of this kind, the agent searched 2024 to 2026 and found only the Smol playbook.
Found: all three keep a constant LR while comparing designs, and leave decay for the end. Smol uses WSD, so a run can be compared mid-way, and a run that was decayed is compared only with another decayed run. Karpathy's overfit stage turns off augmentation, overfits one fixed batch and checks the loss at init. The playbook sets the clip from the logged gradient norms.
Not checked: Stas Bekman's ml-engineering book (mostly infrastructure); the AlgoPerf schedule results.

## Search: learned physics for the guess (13 Dec 2026)

Question: the standard way to let the tracker's guess see other objects and the static scene, how much motion history it gets, and how to train it to forecast without images while staying parallel.
How: three Sonnet agents read TeX for GNS, Interaction Networks, FIGNet, SDF-Sim, MeshGraphNets, MP-PDE; SlotFormer, OCVP, Loci-Looped, SOLD; PlaNet, DreamerV3, Diffusion Forcing, Self Forcing, V-JEPA 2-AC, Gen-points Sec. 3. RigidFormer read again for history and training. arXiv title search for newer learned rigid simulators.
Found: summaries in gns/, interaction_networks/, fignet/, sdf_sim/, meshgraphnets/, mp_pde/, slotformer/, ocvp/, loci_looped/, sold/, planet/, dreamerv3/, diffusion_forcing/, self_forcing/, vjepa2/, rigidformer/. Standard recipe for learned simulators: one-step loss with input noise (GNS) or short rollouts (RigidFormer T = 8, MP-PDE 2 steps); 2 velocities is the big gain over 1. Static scene: a static object (Interaction Networks, FIGNet, SDF-Sim), a ground offset (RigidFormer), or clipped wall distances and boundary particles (GNS); slot models keep the background as one slot. No learned rigid simulator after RigidFormer found.
Not checked: 2025-26 slot world models (Scout 2611.01600, GOLeWM 2611.41536, Slot-JEPA 2610.28074, Slot-MPC 2605.14937; abstracts of the first three show nothing on occlusion or background), HopNet, the GNS and FIGNet figure values (read from bars), code of OCVP, Loci-Looped, SOLD.

## Search: whole image or crop per object (14 Dec 2026)

Question: in the best multi-object video trackers and segmenters, does each object read the whole image or a crop around it; how do they keep small objects sharp; how do they keep cost down with many objects?
How: SAM 2 and SAM 3 TeX and code (already cloned) read by us; three Sonnet agents: VOS (Cutie code, LSVOS 2026 and PVUW 2026 MOSEv2 reports, SAM 2 successors), video panoptic and MOT (Mask2Former TeX, DVIS++, DVIS-DAQ, CAVIS, EoMT, VidEoMT, OMG-Seg, MOTR/MOTIP deformable attention code), single-object, 6D pose and camera 3D MOT (OSTrack, ODTrack, LoRAT, LoRATv3, ZoomTrack, GenFlow, DETR3D, MUTR3D, PF-Track, StreamPETR, Sparse4Dv3). arXiv TeX for each.
Found: every multi-object VOS, VIS and VPS model reads the whole frame, encoded once; focus comes from masked attention (Mask2Former, Cutie), memory (SAM 2/3) or local deformable samples around a reference (Deformable DETR, DETR3D). Small objects are kept by input size (SAM 2 1024, SAM 3 1008, inference at 1288), stride 4 and 8 skip features in the mask decoder, and crop augmentation. Crops are used by single-object and 6D pose trackers (search 4x to 8x the box, FoundationPose 1.2x diameter), and by the MOSEv2 2026 winner only for tiny objects (+2.75 J&F). Many objects: per-object work batched (linear), SAM 3.1 Multiplex 16 per bucket, 5.2x faster at 128 objects. Rows in README, "Does each object read the whole image or a crop".
Not checked: a crop-vs-whole-image comparison at equal compute for one method (none found); 2026 MOT leaders (DanceTrack, SportsMOT); code of VidEoMT, VOS-Agent, LoRATv3; EoMT small-object AP; SAM2Refiner 2502.09660 (TeX unpacked, not read); Sparse3DTrack and PARMA (only grepped); MegaPose margins. Point2Pose's id in README (2604.10415) conflicts with arXiv 2603.28045, to check.

## Check: object tokens with self-attention and whole-image cross-attention; WAFT's where-step (14 Dec 2026)

Question: do 2025-26 leaders in segmentation, video object tracking and 6D pose use one token per object that self-attends to the other objects and cross-attends to the whole image (our frames_step)? How does WAFT find "where" without a cost volume?
How: SAM 3 code (decoder.py, model_builder.py, multiplex_mask_decoder.py) and Cutie appendix TeX re-read by us; WAFT TeX and code (model/waft_a1.py, a2, config/a1) read by us; one Sonnet agent read UniPR's TeX (2603.19616) and searched 6D pose with queries.
Found: SAM 3 detector is that pattern exactly (200 queries, 6 layers: self-attention, text cross-attention, cross-attention to all 72x72 image tokens with a box-to-pixel bias). SAM 3.1 Multiplex puts up to 16 objects' tokens in one two-way transformer with the whole image. Cutie tried object-object interaction and dropped it (appendix). StreamPETR and 4RROW: queries with global attention to image tokens. 6D pose leaders (FoundationPose, WAPR, BOP top) crop per object, nothing between objects; UniPR (stereo, 150 DETR queries, no crop) and MOTPose do the pattern but lead no standard benchmark. WAFT: warp frame 2 features at the current flow, ViT over the whole map, residual, 5 steps; cost volume and warp score alike at 1/8, warp at half the memory; no warp is far worse.
Not checked: YOPO (2508.14965) internals; WAFT appendix and WAFT-Stereo; any newer flow leader than WAFT.

## Check: how detection leaders turn a query into a box; our coarse and box heads (14 Dec 2026)

Question: are the 2025-26 COCO leaders DETR-style, and do they predict a distribution per box edge rather than a shift and log-scale? How do they and the 3D ones go from a query to a position and a box, against our coarse head and box head (frames_step, box_around)?
How: one Sonnet agent read RF-DETR paper and code (lwdetr.py, configs), DEIMv2 paper, YOLO26 and VajraV1 abstracts, leaderboard snapshots; SAM 3 decoder.py, D-FINE, StreamPETR and Sparse4Dv3 notes and TeX re-read by us.
Found: the real-time leaders (RF-DETR, DEIMv2, D-FINE, DEIM) are DETR-style; YOLO26 is not. D-FINE, DEIM and DEIMv2 predict per-edge distributions; RF-DETR, highest AP of them, predicts a shift and log-scale on the reference box, the same form as our box_around. All refine the box after every decoder layer, reference detached between layers, every layer supervised, L1 5 GIoU 2. SAM 3: sigmoid(inverse_sigmoid(ref) + delta), refined per layer, detached. Sparse4Dv3: anchors carried to the next frame by ego pose and velocity, refined per layer. StreamPETR: motion carried implicitly by motion-aware layer norm.
Not checked: overall COCO leaders (Co-DETR 66.0 test-dev, ScyllaNet, CW_Detection, DINO-X) papers; RF-DETR decoder layer count; StreamPETR and Sparse4Dv3 box heads in code.

## Check: how trackers keep an object's look (14 Dec 2026)

Question: do 2025-26 object pose trackers and video object trackers keep a fixed first frame, chosen keyframes, or a 3D model built while tracking, do they render it at the current pose, and does any use an image-to-3D generator to fill the unseen side while tracking?
How: SAM 2, Cutie, SAMURAI, DAM4SAM, SAM2Long, Point2Pose, FoundationPose, GRC-Pose notes re-read by us; one Sonnet agent read 6DOPE-GS, Any6D, UA-Pose, Point2Pose, GRC-Pose (arXiv text).
Found: VOS keeps the prompted first frame always plus recent frames (SAM 2/3: prompted frames, 6 recent, 16 object pointers); SAMURAI and DAM4SAM choose which frames enter memory by quality or distractor rules; Cutie adds a pooled object memory. Model-free 6D: keyframes chosen by view (UA-Pose: first kept, add at 10 deg; Point2Pose: 10 deg or few points; 6DOPE-GS: largest mask per view cluster) and a 3D model built online (6DOPE-GS Gaussians, Point2Pose TSDF with colour, UA-Pose SDF), rendered or registered at the current pose. Generators: Any6D and UA-Pose (InstantMesh), GRC-Pose (SAM 3D Objects) use one, run once, never updated; UA-Pose replaces it with a model trained on tracked frames.
Not checked: STORM (2511.09771), BIT (CVPR 2025), GSGTrack, KV-Tracker; UA-Pose's metric; GRC-Pose's memory rule in full. references/grc_pose/source also holds another paper's figure caption (KineFuse), to sort out.

## Head size after a frozen backbone (14 Dec 2026)

Question: width, depth, trainable parameters of the part after the frozen backbone in SAM 2/3, DETR decoders, point trackers, pose refiners, and what they found on scaling it.
How: local TeX and code (sam2, sam3, dfine, cotracker3, tapip3d, foundationpose, wapr, delta); arxiv.org/src TeX for RF-DETR 2511.09554, DEIMv2 2509.20787, D-FINE 2410.13842, AllTracker 2506.07310, Track-On 2501.18487, Track-On2 2509.19115, TAPNext 2504.05579, MegaPose, GenFlow, Co-op, GoTrack; RF-DETR and DEIMv2 repo configs.
Found:
- SAM 2 memory attention 4 layers, d 256, ffn 2048 (about 6M, own count); ablation (sam2.1_arxiv.tex, memory attention table): (2 self, 2 cross) SA-V val 67.3 at 1.13x speed, (4,4) 68.3 at 1.00x. SAM 3: about 100M for detector and tracker (6+6 layer d 256 detector, same 4-layer tracker) out of 848M (main.tex line 1392).
- DETR decoders: D-FINE 256/1024 wide, 3 to 6 layers (X 384/2048); DEIMv2 192 to 256 wide, 4 to 6 layers; RF-DETR 256/2048 at every size, only depth (2, 3, 4) and resolution change across N/S/M, chosen by NAS that never searched width. About 1.6M per RF-DETR decoder layer.
- Point trackers: CoTracker3 and TAPIP3D updater hidden 384, 3 time + 3 space blocks, about 22M (own count); CoTracker3 halved CoTracker2's 6+6, 27% faster, no accuracy ablation. AllTracker head about 4M; 2/3/4 refinement blocks 55.7/56.8/56.1. Track-On2 23.6M learnable on frozen DINOv2-S. TAPNext S 56M, B 194M (scores not extracted).
- Pose refiners: FoundationPose about 17M (CNN to 512 ch, one 512-wide transformer layer per output); WAPR the same CNN plus a 2-layer trunk; no refiner paper sweeps capacity; FoundationPose transformer vs conv of similar size: ADD 91.52 vs 90.77.
Not checked: TAPNext S vs B scores, SAM-6D, StreamTAP3D and Track-On-R sizes, RF-DETR XL decoder config.

## Check: how trained networks turn correlation into a rigid pose, and networks that ignore their correlation (14 Dec 2026)

Question: our tracker ignores its where-step correlation (shuffled or zeroed, no change). How do the leaders turn dense matches or correlation into an object or camera pose inside a trained network (solver on flow plus confidence, or regression from a pooled token), what is supervised, and what is reported about a network ignoring its correlation?
How: three Sonnet agents (camera pose: DROID-SLAM 2108.10869, DPVO 2208.04726, DPV-SLAM, MegaSaM, ViPE, DINO-VO 2604.04055, VGGT; object pose: SCFlow CVPR 2023, SCFlow2 CVPR 2025, GenFlow, Co-op, GoTrack, PFA, FoundationPose, MegaPose; ignoring correlation: web search). Checked by us in the source: RAFT-3D TeX (Sec. Supervision, table:ablations), DROID-SLAM main.tex Sec. 3.2 and supp, DPVO loss and schedule, SCFlow PDF text (Eq. 4, Table 5), GenFlow table:ablation_genflow, 2510.13317 TeX Sec. 3 and tab:cost_fade. Sources kept in droid/, dpvo/, megasam/, dinovo/, scflow/, scflow2/, coop/, pfa/, nocostvol/ (source only).
Found:
- Flow plus confidence into a differentiable solver, trained end to end, supervised on both pose and flow: DROID-SLAM (dense BA, Gauss-Newton, L_pose plus L_flow over every iteration), DPVO (10 L_pose + 0.1 L_flow, poses fixed to truth for the first 1000 steps), RAFT-3D (Dense-SE3 Gauss-Newton per pixel, rigid-motion embeddings, flow and inverse-depth loss plus 0.2 on the revisions), GenFlow and Co-op (differentiable PnP), SCFlow2 (RAFT-3D layer). Correlation always enters as a 7x7 (or 2r+1) lookup at the current estimate, through 2 conv layers or an MLP, added or concatenated to context in a GRU or transformer.
- DROID supp: "unstable and prone to failure if the DBA is not used during training."
- Regression from the correlation: SCFlow regresses the pose from the GRU state plus its supervised intermediate flow, with L = sum gamma^(N-k) (L_pose + alpha L_flow). Table 5 (YCB-V ADD 0.1d): PnP 61.9, regressor 63.6, shape-constrained lookup 67.6, both 70.5.
- GenFlow table:ablation_genflow (BOP mean AR): flow only plus RANSAC-PnP 66.3; shape-constraint with L_flow plus L_pose 69.8; full 70.7.
- Pooled-token regression with no correlation: FoundationPose, MegaPose (concatenate rendered and observed, regress); VGGT for camera.
- Ignoring correlation: no paper says a pose network ignores its correlation. 2510.13317 (ReCoVEr, Sec. 3) finds flow nets "less dependent on their cost volume" when a context branch gives an initial estimate; SEA-RAFT trained without a cost volume is far worse (tab:cost_fade), fading or cutting it later costs little. DeepRM (2205.14474, snippet only): flow loss 86.8 vs 85.0 without, flow "stabilizes the training". ControlNet zero-init grows slowly ("sudden convergence" after 3k to 7k steps, FAQ; ControlNeXt 2408.06070 snippet).
Not checked: DROID and DPVO ablation numbers (figures only); SCFlow2's own ablation (commented out in its TeX); DeepIM's flow-loss ablation; Pi3, AMB3R, VGGT-SLAM; any 2025-26 multi-object rigid pose net from correlation (none found); CoTracker3 or LocoTrack ablations that remove the correlation.

## Search: training on own predictions cheaply (15 Dec 2026)

Question: how do 2025-26 online trackers and sequence models train on their own past predictions without a full frame-by-frame no_grad run before every step (ours: 2 s rollout against a 0.3 s parallel step)?
How: three Sonnet agents (sequence models: parallel scheduled sampling, DAgger/DART, async LLM RL, pushforward in weather and PDE models; AR video and driving: Resampling Forcing, SVI, BAgger, CAT-K, PRA; trackers: ARTrack/V2, DeepIM, se(3)-TrackNet, MOTR successors, Track-On2, TAPNext, AllTracker), arXiv TeX and ARTrack code. Checked by us in the source: Aurora Nature_SM.tex (replay buffer, 4000 starts, refresh every 10 steps), parallel SS main.tex (Table multiwoz, 25% slower), SVI arxiv.tex (error bank, p 0.5), ARTrack ltr_seq_trainer_v2.py (eval, no_grad explore, then train), DPVO and DROID training sections.
Found:
- Same as ours (sequential no_grad rollout, then a parallel step, detached): ARTrack/ARTrackV2, Resampling Forcing, CAT-K. Resampling Forcing: sequential beats a parallel stand-in (90.46 vs 88.01).
- Rollout inside the step with gradients: DPVO (15 frames, 7 added one at a time, poses true for the first 1000 steps), DROID (7 frames), MOTR family (5 frames), SambaMOTR (10 frames, gradient on last 5).
- Cheaper, own starts reused: Aurora replay buffer (one predicted step per training step written back, fresh data every 10 steps, no extra cost); SVI error bank; BAgger and DAgger rounds (rollout once per round); async LLM RL tolerates rollouts up to 8 steps stale with a correction (AReaL), 16 steps per batch (PipelineRL).
- Parallel passes: parallel scheduled sampling, 1 pass at p 0.5 enough, 25% slower; one pass from true history gives one-step error only, accumulated drift needs about as many passes as frames. Backprop through the first pass hurts (1906.07651).
- Pose trackers (se(3)-TrackNet, FoundationPose, DeepIM) use truth plus noise; none found trains on its own drift. Point trackers (Track-On2, TAPNext, AllTracker) feed no coordinates back.
Not checked: Self-Forcing++, Rolling Forcing, Causal Forcing, CausVid, LongLive, Self-Aligned Forcing (source only in saf/), NeuralGCM, ODTrack, AQATrack, ARTrack v1 text; exact cost ratios for Resampling Forcing, BAgger, SVI, CAT-K; no paper ablates own versus true previous inputs for a pose tracker.

## Check: keyframe rules (15 Dec 2026)

Question: in object trackers, when does a frame become a keyframe, which keyframes does the current frame use, and how big is the pool?
How: read BundleSDF's BundleTrack code (Bundler.cpp, Frame.h, config_ho3d.yml) and BundleTrack's (Bundler.cpp, config_ycbineoat.yml); re-read Point2Pose appendix, DAM4SAM Sec 3, SAMURAI Sec 3 TeX; UA-Pose and 6DOPE-GS from the 14 Dec check.
Found: view-angle keyframes are the rule. BundleSDF 5 deg, BundleTrack, UA-Pose, Point2Pose 10 deg, from every keyframe, on the object's rotation; BundleSDF ignores roll about the camera axis. Frame 0 always kept; failed frames never added. The current frame uses t-1 plus keyframes chosen by covisibility (BundleSDF, 10) or by rotation (BundleTrack, 15). Pools unbounded in BundleSDF and BundleTrack, 30 in UA-Pose; video segmenters keep 7 slots.
Not checked: SAMURAI's threshold values (in its code); 6DOPE-GS cluster count; BundleSDF paper text; why BundleSDF reads non_neighbor_max_rot at the top level while the config has it under bundle.

## Check: how others make the look and the rollout cheap (15 Dec 2026)

Question: for each part of the tracker (network.py, train.py at 4f21306 plus the replay buffer), the standard form and where ours is heavier.
How: code only, from clones in references/: CoTracker3 cotracker3_online.py, SEA-RAFT core/corr.py, SAM 2 sam2_base.py, transformer.py, sam2_video_predictor.py, RELEASE_NOTES.md, FoundationPose run_demo.py, estimater.py; TAPIP3D, DPVO, DROID, AllTracker from their summaries.
Found: dense correlation is computed once per frame pair and only indexed per iteration (RAFT family); CoTracker3 re-samples features per iteration but has few tracks and no per-track loop. SAM 2 re-concatenates memory and reprojects K/V every frame (as ours) and gets its speed from compiling every per-frame module. Counts match ours: 4 training iterations (CoTracker3, TAPIP3D, AllTracker), radius 3 and 4 levels (CoTracker3), 2 tracking refinements (FoundationPose).
Not checked: RAFT's paper text on alt_cuda_corr speed; whether torch.compile fuses grid_sample with the following einsum; SAM 2.1's FPS gain in numbers.

## Check: memory as recent frames plus keyframes (15 Dec 2026)

Question: how many frames trackers with selected memory keep, how they choose when the pool is over the cap, whether recent frames stay alongside, and how such a memory is trained in parallel. Read: SAMURAI code (sam2_base.py samurai_mode, sam2.1_hiera_l.yaml), SAM2Long main.tex Sec 3.3 and 4.1, Cutie memory_manager.py and eval_config.yaml, DROID-SLAM train.py and graph_utils.py and main.tex Sec 3.4. Rows in README "Keyframes in trackers".

## Search: object model with appearance (15 Dec 2026)

Question: how trackers that build an unknown object online store its shape and appearance (mesh, SDF, Gaussians, feature points, latents) and measure a frame's pose against it. Three sonnet agents in parallel (Gaussian and SDF trackers; feature point clouds; feed-forward latents and streaming reconstructors), reading arXiv HTML and PDFs; arXiv API rate-limited (429). KV-Tracker checked by me (keyframe rule, protocol). Not read: GS-Pose and iG-6DoF methods, Grasp in Gaussians 2604.12929, OCH3R 2605.13018, NeuSE, DSP-SLAM++ 2606.25953, appendices of the long HTML pages. NovaSplat's cost differs between the two reads (2.6 s and 56 s a image). Table in README "Object model for tracking".

## Search: object pose benchmarks 2026 (15 Dec 2026)

Question (user): FoundationPose is not the state of the art; which benchmarks are still used in 2026 and who leads them. Four sonnet agents: BOP leaderboards (curl of bop.felk.cvut.cz, tables parsed and sorted), YCBInEOAT / HO3D / YCB-Video tables of 2025-26 papers, HOT3D and newer video sets, and a count of benchmarks in 76 papers from 2026 (arXiv listings and HTML; CVPR and ECCV open-access pages and Scholar not reached, venue as on arXiv). Not found: papers for SHARP, CIPE-6D++, 3PT-Pose, X0; a BOP 2025 or 2026 report; any HOT3D tracking leaderboard. Not read: RoPT supplement, category-level tracking 2025-26, DexYCB / ARCTIC / ADT object tracking. Table in README "Object pose benchmarks used in 2026".

## Search: 3D tracking benchmarks of every family, 2026 (15 Dec 2026)

Question: beyond object 6D pose, which benchmarks do 2026 papers report on in every family that tracks things in 3D over video (point tracking and 4D, 3D MOT and SOT, scene flow, hand-object, category level), who leads the used ones, and has any paper run point trackers and pose trackers on the same rigid-object clips.

How: four sonnet agents in parallel. arXiv API listings until rate-limited (429), then web search; tables read from arXiv HTML pages, PDFs grepped, or TeX source (ProxyPose, checked by me from its TeX). Leaderboards read live: nuscenes.org tracking, cvlibs.net KITTI tracking, sceneflow.argoverse.org 2026 challenge. About 50 point tracking and 4D papers, 21 3D MOT papers, about 16 scene flow papers, 6 SOT, 5 hand-object, 6 category-level.

Found: counts and leaders in README, "3D tracking benchmarks used in 2026", subsection "Wider". Point tracking and 4D is the largest family (TAPVid-3D 24 papers, WorldTrack 15). 3D MOT is nuScenes (8) and KITTI (4), boxes with yaw only, none by points. Scene flow is Argoverse 2 (6). The only paper with point trackers beside pose trackers on the same clips is ProxyPose 2607.06555 (HO3D, YCBInEOAT); Point2Pose, SPOT and Real2Sem2Real are partial.

Not checked: CVPR, ECCV, NeurIPS proceedings pages directly (venue counts are lower bounds); Waymo and Argoverse 2 tracking leaderboards; SemanticKITTI 4D panoptic leaderboard; indoor 3D MOT beyond a search; KITTI scene flow and FlyingThings3D result tables; method details of NEMOT, DINO-MOT, SCCTrack, BindTrack (leaderboard rows only); SPOT's bar values; non-rigid surface tracking.

## Render-and-compare refiner details, 2025-26 (15 Dec 2026)

Question: how the 2025-26 leaders compare an object model with the image (what is rendered, crop, renderer, features, iterations, training, model-free gaps), to make our dense compare step use a render of the object model.

How: read WAPR repo (recipe.py, ogl.py), RoPT ablation, FoundationPose code as background; Co-op, GenFlow, ICG+ texture (2607.23468), compact pose graph (2610.11815) from TeX; one sonnet agent read GoTrack (TeX and repo) and UA-Pose (TeX).

Found: summaries in coop/, genflow/ (Refiner in detail), gotrack/, uapose/, icgplus/, cpgraph/. Only WAPR has its own render-and-compare refiner among 2026 leaders, and its compare step is FoundationPose's; the flow refiners are GenFlow (correlation volume, ConvGRU), Co-op and GoTrack (cross-attention, PnP).

Not found: GoTrack training lr, batch, steps; render times per object for GoTrack and Co-op; UA-Pose code; CIPE-6D++ paper.

## Search: closest projects (2026-12-16)

Question: new projects close to ours since 13 Dec: object-centric 4D reconstruction or tracking from video, learned 6D object pose tracking, 3D point trackers that group points into rigid bodies, video to physics scene builders, and their priors; and code released since for listed projects.

How: arXiv API sorted by date, 29 queries (3D point tracking, 6D pose tracking, 6D pose, unseen pose estimation, FoundationPose, TAPVid-3D, object-centric 4D, 4D reconstruction, 4D tracking, monocular video physics, real-to-sim, simulation-ready, rigid body video, rigid scene flow, amodal 3D, shape completion, SAM 3D, Kubric, slots, object permanence, digital twin, articulated 4D, model-free pose, forecasting 3D points, physics world models), then all cs.CV submissions 11 to 15 Dec (568) filtered by keyword; abstracts of 25 new ids; 3 web searches (little new). GitHub API for COG4D, RoboWorld4D, MoGe, TrackOpt, SM4RT, PhysCoder, iSEE, OVOW, and repo searches for Aion, WildTrack3D, MoGe-4D, 4RROW, MoCA4D, Point4Cast, VGGM-Nexus. TeX read: COG4D (method, experiments), RoboWorld4D (method, coherence and ablations), VGGM-Nexus (TAPVid-3D table).

- COG4D (2612.22443): persistent objects (completed mesh, scale, pose per frame) from RGB video by frozen pi^3, SAM 3, SAM 3D, MASt3R render-to-frame matches and one track-level robust fit with a smooth-motion term; the joint fit is worth 0.677 to 0.894 scene F-score over per-frame fits. Verdict: closest new project; our anchor step and object state as a pipeline; code promised. references/cog4d/summary.md
- RoboWorld4D (2612.23210): mask-free soft rigid groups by learned embeddings and a weighted Kabsch per point, gated; rigidity error halves, per-point error unchanged. Verdict: the standard form of a learned rigid layer on points. references/roboworld4d/summary.md
- WildTrack3D (2612.12963): released 15 Dec with weights, training code and WildTrack3D-2M (78,400 Kubric clips with 3D box tracks, CC BY 4.0), SAM Licence. Verdict: now runnable as a learned many-object reference.
- VGGM-Nexus (2612.22103): ADT APD 35.4 (minival, 48 frames); its table puts CoTracker3 plus VGGT-Omega depth at 40.3. Verdict: no; the lifted 2D tracker is a cheap baseline. references/vggm_nexus/summary.md
- VPT (2612.16380), FORGE3D (2612.18731), AHa-3D (2612.15487), 4DCodeArena (2612.22564), GeoReact (2612.20925), StreamST-WM (2612.20875), Track Action Model (2612.22942): rows only, abstracts.
- Seen and dropped: CHASER, Mono4D, Mosaic4D, CROSSBOW, GenMap, Construct3R, Dr.Agent, Twin-in-the-Loop, WorldScape 3.0, EvolveWM, Bri4Dge, ScaleMore, SurgForecast, EgoHOIR, EgoReal2Sim (people, robots, rendering or agents; not our task).
- Code: still none for Aion (project page only), MoGe-4D (microsoft/MoGe unchanged), 4RROW, MoCA4D, Point4Cast; TrackOpt still page only.

Not checked: COG4D V2X-Real and protocol appendix; VPT and StreamST-WM beyond abstracts; CVPR 2027 submissions not on arXiv; cs.RO listings beyond the keyword queries.

## 17 Dec 2026: direct relative-pose regression against a reference, model-free

- Read again: cpgraph tables (benchmark_rgbd, fm_detailed, hoi4d_auc_rot, runtime_per_dataset): UNOPose and One2Any run as pose relative to frame 0 on four tracking sets, and UNOPose frame to frame.
- Searched: One2Any (2505.04109, ROC-map regression, CVPR 2025), UNOPose (2411.16106, correspondences with an overlap predictor, CVPR 2025), direct-regression trackers (2209.07589 chains relative poses; T6D-Direct). Abstracts only.
- Not found: a 2025-26 model-free tracker that regresses pose from a token against frame 0 and is near the leaders on HO3D or YCBInEOAT.

## 17 Dec 2026: do depth models use motion across frames

- Read again: depth_pro_2, vggt_omega, vipe summaries; megasam/source 03-method.tex (DROID flow, BA, then a video depth fit with a flow term); depth_anything_3/repo README (one plain transformer, monocular or multi-view).
- New: GemDepth (2605.10525) through a page summary: predicted poses and cross-frame attention, no flow. Search also named DVD (2603.12250), StereoDiff (2506.20756), FlashDepth; not read.
- Not read: the DA3 paper itself; no paper found that compares mono and multi-frame depth accuracy for the same weights, except Depth Pro 2 Table 20 (jitter only).

## 17 Dec 2026: 4D models against depth models on video depth

- Read: arrow/source tab/video_depth.tex and tab/3d_reconstruction.tex; 4rrow/source 4_results_vis.tex (D4RT better on Sintel 4D points); 4RC (2602.10094) Table 3 through a page summary; MoDiR (2611.38529) TeX supplement: depth at moving track points, scale and shift fitted on static points (its own ablation only).
- Search snippet only, unchecked: Uni4D (2503.21761) scores Sintel depth on dynamic masks, UniDepth 0.178 vs Uni4D 0.226; U4DR (2612.01487) whole-scene AbsRel.
- Not found: a table scoring 4D models and VGGT, pi3 or DA3 on moving pixels apart.

## 17 Dec 2026: a light multi-frame depth and camera model to freeze

- Read: Pi4 (2611.23144) TeX, tables/geometry_results.tex and sections; Depth Pro 2 Tables 1, 13; DA3 Tables 2, 3, 8 and README; VGGT-Omega README memory table and Sec 4.1; Pi3 README licence; VGGT-mu (2611.36151) Tables 1, 2.
- Searched for small multi-frame models from June 2026 on: only VGGT-mu (camera only), X-Lens (2607.12993, 0.04B, fisheye multi-view metric depth, no video depth) and PVGT (2612.03790, adds to VGGT-Omega). DVLT (Deja View, 117M) is in Pi4's Table 2 (video depth Sintel 0.211, Bonn 0.045, KITTI 0.060); its weights and licence not checked.

## 17 Dec 2026: papers that already do our idea

Question: which papers take a pretrained multi-frame geometry backbone and train it to output a connected 4D scene (each pixel at every time), then objects with a rigid move per frame, then bodies for a physics engine; how close is each.

- Read: 4RC (2602.10094) HTML v2 Sec 3, 4, Tables 1, 5, 7, App A.1 and README, through a Sonnet agent; Pi4 (2611.23144) TeX method, limitations and tables/tracking_evaluation_results.tex. Summaries rewritten: 4rc/, pi4/.
- Searched: arXiv API by date (rigid motion feed-forward 4D, object-centric 4D, instance 4D, SE(3) per object, dynamic VGGT fine-tune, video to physics feed-forward, simulation-ready from video), abstracts only.
- New: Flow4RT (2611.40995, rigidity-weighted closed-form fit, WorldTrack), PhysVerse (2612.04049, feed-forward material maps into MPM, soft bodies). Seen: Ani4D (2612.06393, one rigged asset, LBS), Gen4P (2610.22371, video generator backbone), Lucida (2608.30821, per video).
- Not found: a learned model on a pretrained 4D backbone that outputs rigid bodies with mass, shape and contacts for an engine; a model that outputs per-object rigid moves without boxes and also scores hidden points.

## 17 Dec 2026: which released model to start from for objects with rigid moves

- Read again: ARROW TeX tab/worldtrack.tex (APD all and dynamic, ADT, DR, PO, PStudio), tab/video_depth.tex, tab/3d_reconstruction.tex; Pi4 tables/tracking_evaluation_results.tex.
- Checked repos and HF through two Sonnet agents: ARROW (weights, 1.32B, no training code yet), UniQuery4R (weights, inference only, 25.7 GB for 20 frames at 504 px), OpenD4RT (weights and full training code), OmniX and D4RT (nothing released), Pi3/Pi3X (training branch), VGGT and VGGT-Omega (training code; Omega gated), DA3 (no training code), SM4RT (train.py), MoSE3, 4RC, Flow4RT, Pi4 (inference only).
- Not found: memory for 24 frames for ARROW, DA3, SM4RT, 4RC, MoSE3; any hidden-point score for any candidate; Pi4 and ARROW in one video depth table.

## 17 Dec 2026: do depth and 3D encoders know objects, against DINO

- Read (TeX, verbatim rows in each summary): Depth Anything v1 Table 11 and Sec 3; PanSt3R Table 4; Multi-View Foundation Models recon_vs_lift table; FiT3D out_of_domain table; Splat and Distill results_ood_datasets table; 4RROW ablation_timedino_vis and ablation_dart_to_arrow; MoCA4D supplementary.
- Through Sonnet agents: Depth Anything v2 App. B.1 Table 8 (no DINOv2 row); DA3 and Depth Pro (no segmentation, main text); Lexicon3D, Probing3D, Feat2GS (no 3D model on segmentation); SAB3R, IGGT, Uni3R (no 3D-vs-DINO ablation); Geometry Meets Vision 2510.03104 (figures only).
- Dropped: 2512.11574 (VGGT 0.190 vs DINOv2 0.763 mIoU was in an early version; the current TeX has VGGT commented out); MaskedVGGT 2611.32297 (withdrawn).
- Not found: a frozen or linear probe of DA3, Pi3, Pi4, VGGT-Omega or CUT3R features for instance masks or object tracking against DINOv2 or DINOv3; any 4D model ablating a depth backbone against DINO for objects (4RROW compares VideoMAEv2 and TimeDINO only; MoCA4D and SM4RT have no backbone ablation).

## 17 Dec 2026: a per-object memory over a video, decoded into the whole shape

Three sonnet readers in parallel: slots to 3D on MOVi (OSRT, DORSal, SlotLifter, ObSuRF, uOCF, Neural Assets); video to object latent to shape (SAM 3D-Video, Stream3D, MV-SAM3D, ShapeR, ReconViaGen, Amodal3R, 4DAnything, COG4D, tttLRM, LaCT); shape VAEs and shape codes in tracking (3DShape2VecSet, Hunyuan3D ShapeVAE, TRELLIS, TRELLIS.2, Direct3D-S2, Dora, TripoSG, DeepSDF tracking, DSP-SLAM, FroDO, NodeSLAM, Mesh4D). TeX checked for SAM 3D-Video, Stream3D, MV-SAM3D, ShapeR, Mesh4D, Hunyuan3D 2 table, 4DAnything. A reader said SAM 3D-Video fine-tunes SAM 3D; the TeX says it does not. Not read: Scene-SAM3D in full, Motion2VecSets, LoG3D, ShapeGen, 2504.17812, 2507.20855, Dual-State Slot Attention 2606.12601.

## 18 Dec 2026: which shape autoencoder holds each object's code

Three sonnet readers (vecset, sparse voxel, newest), TeX via arxiv.org/src: Hunyuan3D 2 recon table, Dora table_compare, 3DShape2VecSet, TRELLIS, TRELLIS.2 Tab 1 and ablation (checked by me), Direct3D-S2, SAM 3D Objects, LoG3D, ShapeGen, LiTo. Hunyuan3D-2mini configs and TripoSG README read directly. TripoSG arXiv source download truncated. Not read: Sparc3D, UniLat3D, Ultra3D, TripoSF, LaGeM, COD-VAE, FlashVDM, Step1X-3D, Hunyuan3D 2.5/3.

## 18 Dec 2026: shape VAEs not read before (follow-up)

Three sonnet readers, TeX: Sparc3D, TripoSF, Ultra3D, UniLat3D, Step1X-3D, Hunyuan3D 2.5, LaGeM, COD-VAE, ZipTok3D, LoST (2603.17995, partly), variable-length 3D compression (2611.21802, not read). ZipTok3D table and COD-VAE README checked by me. Not opened: OAT 2504.02817, VAT 2412.02202, Hunyuan3D-Buffalo beyond a grep.

## 18 Dec 2026: TRELLIS.2 and Hunyuan3D 2.1 architectures, for docs/image_to_3d.html

Read by me: TRELLIS.2 TeX (2512.14692) and HF microsoft/TRELLIS.2-4B pipeline.json and ckpts configs; Hunyuan3D 2.1 TeX (2506.15442 doc/Train.tex) and HF config; Hunyuan3D 2.0 TeX and HF config. Written in trellis2/summary.md and hunyuan3d2/summary.md.

## 18 Dec 2026: sparse point-track heads on a feature map

Question: how the fastest 2025-2026 point trackers turn a few query points into tracks from a feature map (query feature, head, iterations, output, speed), and which head to copy on top of a pretrained multi-frame backbone's tokens (Pi4's motion decoder).

How: local TeX of TAPNext, AllTracker, CoTracker3, TAPIP3D and the Pi4 code (pi4/models/heads/tracking.py); two sonnet agents on arxiv.org/src TeX for LocoTrack 2407.15420, Track-On 2501.18487, Track-On2 2509.19115, CoWTracker 2602.04877, D4RT 2512.08924, ARROW 2610.01314, VGGM-Nexus 2612.22103, Aion 2612.15409, 4RROW 2612.01686, VGGT 2503.11651, SpatialTrackerV2 2507.12462; Fast Spatial Tracking (CVPR 2026) from the CVF PDF.

Found: two families of one-pass heads on a backbone. Sampled-feature queries with cross-attention into the frame tokens (Fast Spatial Tracking on Pi3: 2.2 ms decoder per frame for 50 tracks; VGGM-Nexus), and D4RT-style queries of 9x9 RGB crop + Fourier(u,v) + time (D4RT, ARROW, Aion, 4RROW), which ARROW finds better than the sampled feature by 1.39 APD (tab:ablation-paper-design). Iterative correlation heads (CoTracker3, LocoTrack, TAPIP3D, SpatialTrackerV2) and dense warp heads (CoWTracker, AllTracker) cost more per point. TAPNext: coordinate classification beats regression, 55.0 against 44.7 AJ. Table in README.md, "Sparse point-track heads".

Not checked: code of every paper; head-only parameters and per-point cost for Fast Spatial Tracking, D4RT, ARROW, Aion, 4RROW; how Fast Spatial Tracking's 2.2 ms scales past 50 tracks; Fast Spatial Tracking's stage count and its Table 3 values (PDF text scrambled); TAPNext++ speed; LocoTrack's iteration figure; Track-On-R and K-Track (ids not found).

## 18 Dec 2026: how trackers recover after a loss, and learned guesses

Question: how 2025-26 rigid object pose trackers recover after losing the object, smarter than FoundationPose's fixed starts plus scorer: when they re-guess, how guesses are made, how one is picked.

How: read FoundationPose main.tex and estimater.py, RoPT and ICG+ TeX myself; two sonnet agents on arXiv HTML and abstracts, one on loss tests and recovery (RRTrack, RGBTrack, SuperPose, Point2Pose, FoundationPose++, ORB-SLAM3), one on learned or few guesses (WAPR, WALDO, RayPose, Flose, GigaPose, FoundPose, FreeZeV2).

Found: a check every frame and re-guessing only on a loss; guesses from keyframe or render matches with a robust fit, retrieval, or a few around a motion forecast; picked by inlier count or a render-vs-image scorer. Table and the recipe mapped to our stage 2 in README.md, "Recovering a lost rigid object". RayPose (2510.18521): diffusion over ray maps, one guess per template, 8 templates, AR 61.2 vs FoundPose 60.9. Flose (2602.19719): flow matching over point positions then RANSAC, instance-level only.

Not checked: BundleSDF, KV-Tracker, MonoTracker, OPT-Pose, PoseStreamer, Moving6DPoSe, SpyroPose, PicoPose, PoseGAM, One2Any, 3PT; WAPR's tables; FreeZeV2's method; the ORB-SLAM3 inlier figure (from memory); references/rrtrack/source holds another paper (KineFuse), RRTrack numbers come from its arXiv HTML.

## 18 Dec 2026: DINOv2 features on mesh points for pose guesses (FreeZe, FreeZeV2, FoundPose)

Question: DINOv2 size, layer and resolution, a geometric feature or not, how per-point features are made, RANSAC settings, for matching frame features to a known textured mesh's points.

How: arXiv TeX of 2312.00947, 2506.09784, 2311.18809, read myself, kept in freeze/, freezev2/, foundpose/source.

Found: in README.md, "Pose guesses by matching DINOv2 features to the mesh's points".

Not checked: point-splat against mesh renders (no paper tests it); FreeZeV2's exact layer index; SAM-6D's and FreeZeV2.1's details; anything 2025-26 newer than FreeZeV2 on this exact recipe (WALDO, 2511.15874, uses learned 3D-3D matches, K=8 fits, no code).

## 18 Dec 2026: motion cue for finding moving objects with a moving camera

Question: do 2025-26 moving-object segmenters feed lifted 3D world motion (depth and camera applied by formula), raw 2D flow with depth and camera, both, or 2D flow only? What does lifting lose?
How: two sonnet agents searched (field survey, 2025-26 leaders); I checked the input and ablation claims in the TeX of Dynamo-Depth, Dave et al., SegAnyMo, GeoMotion, RigidMask and GMOS. Sources in references/<name>/source.
Found: leaders feed raw 2D motion plus geometry and learn ego-motion (b); RigidMask 2021 is the only (c); no (a)-vs-(b) ablation exists. See README block of the same date.
Not checked: RoMo, MegaSaM, VGGT4D numbers are from arXiv HTML read by an agent, not TeX; Who Moved? (2611.40498) abstract only; ZeroMSF, MoSAM, DynoSAM not searched; SegAnyMo DAVIS16-M is 89.5 in its Tab. 1 but 89.1 in its ablation.

## 18 Dec 2026: big frame-to-frame motion in model-based 6D tracking

Question: what do the 2025-2026 leaders in model-based 6D tracking do when an object moves further between frames than the refiner was trained for (start guess, inputs, output, training range, iterations, pretrained weights)?
How: re-read our copies of FoundationPose (suppl.), WAPR (summary, tracking.py), RoPT (Sec. 3, ablation table), DynamicPose (TeX), GoTrack, GenFlow, DeepIM and se(3)-TrackNet; checked the WAPR weights again (401); web search for 2026 fast-motion trackers.
Found: the leaders fix the start (last pose plus a mask + depth translation start, forecast rotations, a scorer) rather than widen the refiner's training; WAPR alone trains to 90 deg. RoPT's ablation shows the gain.
Not checked: Event6D, TORVIC (event cameras); MegaPose training code licence and noise were not reread.

## 18 Dec 2026: one masked RGB-D frame to a placed metric shape

Question: which 2025-2026 model turns one masked RGB frame plus metric depth and K into the object's full shape (and colour) placed in the camera frame, with open weights for 8 GB or an A100?
How: web and arXiv search for 2026 pose-grounded generation; read Trac3R TeX tables and repo; reread our SAM 3D Objects, 3D-Fixer, Pixal3D, TRELLIS.2 notes; agents read CODA and World Tracing abstracts.
Found: Trac3R (2611.39800) leads placed CD on synthetic, BOP and HANDAL against SAM 3D, Pixal3D, ShapeR, CUPID, with open weights.
Not checked: Trac3R GPU memory, Trac3R vs 3D-Fixer on our clips, CODA code, World Tracing licence.

## 18 Dec 2026: one image to a scene of separate whole objects

Question: 2025-2026 state of the art for one image to a 3D scene of separate whole objects (shape and place), networks and chains; which shared benchmark, and the ranking on it.
How: arXiv API queries (multi-instance, compositional, single-image scene generation, multi-object 4D); TeX tables read for Bri3D, DistScene, Mira-Scene, VibeShaping, HIVE-3D, SceneTransporter, CODA; 3D-Fixer reread; GitHub API for code and licences.
Found: MIDI's 3D-FRONT test split is the shared benchmark, BlendSwap second, numbers not comparable across papers. See README block of the same date.
Not checked: CAST, DepR, SceneGen and PartCrafter papers themselves (only as baselines); titles only for TIMI 2603.01371, SimuScene 2606.03994, REST3D 2605.30338, HARMONY 2609.26793, HoloCode 2612.11499, SPOON 2609.39590, 2606.08402, 3D-RE-GEN 2512.17459, CC-FMO 2512.00493, 2610.37046, ReplicateAnyScene 2604.10789, SceneLinker 2602.02974, Pose-Aware Diffusion 2605.00345, HAT-4D 2606.28215.

## 19 Dec 2026: realistic varied simulators and synthetic video sets

Question: the best 2025-26 simulators or synthetic sets that look real (GTA-like) and vary enough: moving-camera video in streets and rooms with people and many objects, true depth and camera, per-object meshes and poses, physics to replay.
How: training-data tables read in our TeX for DA3 (trainingdataset.tex), Depth Pro 2 (training_data.tex) and Pi4 (training_mixture.tex, training_data.tex); GameRealm TeX read; Syn4D and GameRealm Hugging Face cards read; WorldRover abstract; three sonnet agents (simulators, video-generator data, depth-model data) on web pages and snippets, second-hand.
Found: nothing gives all of it. Game captures (GameRealm, OmniWorld-Game, Aether, Matrix-Game) give depth, camera and at most tracks, non-commercial, without tools. Object truth exists only where the authors own the scene (Syn4D, Kubric, WorldRover). Depth Pro 2's largest source is an internal synthetic set (964K scenes, 24M frames, people and pets, moving cameras), not released. Pi4 builds its own 10K scenes from Funes and Sketchfab assets.
Ranked:
1. Syn4D: UE5 photoreal, people and animated objects, depth, camera, masks, per-vertex tracks, meshes and rigs; CC BY 4.0. Missing physics, explicit 6D poses, streets; render code not out.
2. Own Blender renders (Infinigen Indoors rooms, Kubric-style objects, physics in MuJoCo): full truth and replay; BSD and Apache. Missing streets and people.
3. Isaac Sim 5.x with Replicator and Replicator Agent: photoreal, PhysX replay, people, depth, masks, camera. Missing per-vertex export (ours to write), SMPL-X, city assets. Cosmos 3 SDG-PhyxSim is this route with fixed cameras.
4. GameRealm: the GTA-like variety (over 50 games), depth, camera, 3D tracks; CC BY-NC 4.0; Pi4's largest motion source, +1.2 AJ3D for TAPIP3D. Missing meshes, poses, masks, physics, the capture tool.
5. CARLA 1.0 or SimWorld: UE5 streets, depth, segmentation. Missing mesh, pose and SMPL export.
Not checked: Cosmos 3 synthetic set contents, CARLA licence and walker API, UrbanVerse release, Syn4D pose files, OmniWorld game list, MegaSynth, Funes, UrbanSyn, UnrealPose 2601.00991, SAIL-VOS 3D access, ParallelDomain-4D contents.

## 19 Dec 2026: closest projects, 15 to 18 Dec

Question: new papers, code and priors close to ours since the 17 Dec search.
How: arXiv API, newest first: cs.CV listing back to 12 Dec (900 entries) filtered by title words, plus abstract queries (4D reconstruction, 3D point tracking, real-to-sim, shape completion, amodal 3D, physics world model, rigid object video, TRELLIS, SAM 3D, simulation-ready, feed-forward dynamic 4D, scene flow, 6D pose tracking, object-centric video 3D, physics from video). TeX read for PhyState, CamTrace and SDForcer (method, main tables); repos checked with gh.
New: PhyState (2612.28870, forecasting 3D tracks, velocities, collisions from RGB in a latent), CamTrace (2612.22282, placing TRELLIS-family shapes from their own cross-attention), SDForcer (2612.12775, better TRELLIS.2 shape VAE). Seen, not kept: RigiTree 2612.27727 (rig, Gaussians), Mono4D 2612.14568, CROSSBOW 2612.15486 (sharper D4RT), Inertial-JEPA 2612.26477, Narcissus 2612.26114 and Metamorphysics 2612.29337 (robot real-to-sim), PokeBot 2612.25144 (physics from pokes), CSVR 2612.25010, MoWorld-1.5 2612.27264.
Not checked: papers posted on 18 Dec (not yet in the API), OpenReview and CVPR 2027 submissions, GitHub-only releases.

## 19 Dec 2026: pose refinement and tracking against features on 3D points

Question: how leaders track or refine a known object's pose by matching features stored on its 3D points (matching, features, refresh without drift, a training-free version).
How: three sonnet agents, arXiv API and web; TeX read for FoundPose, GigaPose, AlignPose, VPT, STDLoc, PixLoc, PixSfM, Point3R, OnePose++, MFT, GoTrack; Matthews 2004 as text.
Found: README block "Tracking a known object against features stored on its 3D points". FoundPose and AlignPose featuremetric LM on frozen DINO layer 18 is the training-free standard; ICG+ keyframe matches plus Gauss-Newton matches FoundationPose on YCBInEOAT; VPT is the cube-native learned option. Refresh: fixed anchor plus gated frozen set (PixSfM, Track-On, ICG+, MFT).
Not checked: NeRFMatch, PNeRFLoc, GSLoc, DINO-Tracker, OnePose original, feature-metric SLAM, POGS, PG-Pose.

## 20 Dec 2026: how nuScenes 3D tracking leaders handle fast objects

Question: where the leaders look for the object next, how a big jump between frames is handled (velocity, gates, cost), how a re-found object is matched to its old track.
How: arXiv TeX source read for CenterPoint (plus repo pub_tracker.py, pub_test.py), AB3DMOT (plus model.py), SimpleTrack, Poly-MOT, Fast-Poly, MCTrack, OptiPMB, Fusion-Poly, DualViewDistill, Sparse4Dv3 (existing source); arXiv title search for the ids.
Found: summaries in centerpoint/, ab3dmot/, simpletrack/, polymot/, fastpoly/, mctrack/, optipmb/, fusionpoly/, dualviewdistill/. All lidar leaders run the detector on the whole scene and match by predicted or back-projected centres or GIoU with per-class gates; camera end-to-end ones propagate instances by velocity with no association.
Not checked: NEMOT, DINO-MOT, NEBP-V3, LiAuto-Track (not found on arXiv), Waymo leaders, max_age of the CenterPoint leaderboard run, AB3DMOT nuScenes settings.

## 20 Dec 2026: how tracking-by-detection leaders handle fast objects

Question: where the next position is searched, how a big jump is handled, how a re-found object is matched to its old track (ByteTrack, OC-SORT, BoT-SORT, Deep OC-SORT, Hybrid-SORT, C-BIoU, 2025-26 DanceTrack and SportsMOT leaders, Ultralytics defaults).
How: WebSearch for ids; arXiv TeX source of the six older papers, Deep-EIoU and ARC-SORT; TrackTrack from the CVPR open-access PDF and its github repo; Ultralytics YAMLs from github main. Leaders taken from ARC-SORT's comparison tables.
Found: summaries in bytetrack/, ocsort/, botsort/, deep_ocsort/, hybridsort/, cbiou/, deep_eiou/, arcsort/, tracktrack/, ultralytics_track/. Scope cut by the user to the newest, so the older ones are short.
Not checked: sources of McByte, MeMoSORT, NOOUGAT, TDLP, CAMELTrack, SAM3-Deep-EIoU (numbers only through ARC-SORT); mot_survey26 and mot_hpo26 unpacked but unread; the newest YOLO release and its tracker code; TrackTrack supplement.

## 20 Dec 2026: keeping fast objects in multi-object tracking, the newest of each family

Question: for stage 1's lost fast bodies, how the newest trackers find an object's next position, handle a big jump, and match a re-found object to its old track (tracking-by-detection, memory or query trackers, 6D pose trackers).
How: two sonnet agents (the two 20 Dec entries above) for 2D and 3D tracking-by-detection; SAM 3 TeX (video section and disambiguation appendix), SAMURAI TeX, MOTRv2 TeX read here; 6D trackers from the 13 and 18 Dec entries.
Found: sam3/, samurai/, motrv2/ summaries extended. Every family runs a detector or segmenter on the whole frame each frame; the motion forecast only scores or gates the matching (Kalman box IoU in SAMURAI and the SORT line, velocity back-projection in CenterPoint and MCTrack). A lost-then-new object is joined back by SAM 3's duplicate-masklet removal and confirmation delay, by lost tracks kept in matching (TrackTrack, track_buffer 30 in Ultralytics), and by not ending tracks early (SimpleTrack: 91 to 95 percent of Waymo ID switches).
Not checked: SAM2MOT and other 2026 SAM-based MOT; TDLP, CAMELTrack, MeMoSORT sources; whether any of these were tested at 0.5 to 2.4 m a frame.

## 20 Dec 2026: learned multi-object trackers newer than MOTIP

Question: newest learned trackers leading DanceTrack, SportsMOT, MOT17 by learned association or query propagation; how they keep an object that lands far from its predicted spot; cost.
How: leader lists from the ARC-SORT tables (already unpacked); TeX source of TDLP, CAMELTrack, MeMoSORT read.
Found: tdlp/, cameltrack/, memosort/ summaries. Best learned association is TDLP 70.1 and MOTRv2 69.9 on DanceTrack; MOTIP 69.6 with trajectory augmentation.
Not checked: MATR (2509.21715), NOOUGAT, DiffMOT, DeepMoveSORT sources, SAM 3-Deep-EIoU, code of any of the three.

## 20 Dec 2026: a learned predict box for stage 1, trackers and rigid dynamics

Question: what the 2025-26 leaders use to predict an object's next pose in place of constant speed: (1) learned motion models inside trackers, (2) learned rigid-body dynamics that roll objects forward from past states and shape.
How: two sonnet agents. (1) TeX of DiffMOT, TrackSSM, MambaMOT, PlugTrack, MATR, DeepMoveSORT; abstracts of 3D MOT predictors and 6D pose trackers. (2) TeX of RiCo, PaletteSim, HopNet, 3DGSim, JtT; RiCo's table and hyperparameters read here; GitHub checked for RigidFormer, RiCo, HopNet code.
Found: tracker predictors are all 2D box models on 3 to 5 own past boxes, no scene, trained on dancers and sports, 5 to 9 HOTA over Kalman, and Kalman still wins on constant-speed stretches (PlugTrack). No learned motion predictor found in 6D pose trackers (DynamicPose, RGBTrack use Kalman). Rigid dynamics: RiCo (2610.12333) leads MOVi-A/B at 50 to 100 frames; RigidFormer's newer arXiv version reports MOVi-B 100 frames 0.108 m, the older 0.161 that RiCo compares against, so RiCo 0.111 is about level with the newer number. Only RigidFormer tests seen-side-only input. None tests noisy or estimated states. Code: HopNet (non-commercial, checkpoints), RigidFormer unofficial MIT port without weights; RiCo none.
Not checked: NGFF and GSCollision (not found); FlashNeRD 2610.09130, PhysMamba 2610.04014 (seen, off topic); 3D MOT predictors' tables (GRU-Kalman 2411.08433, HybridTrack 2501.01275, STT 2405.00236, StreamMOTP 2406.19844); MIMOT; a systematic cited-by search of RigidFormer and FIGNet; parameter counts of RiCo and PaletteSim; PaletteSim's arXiv id.
- 20 Dec 2026: how RiCo and RigidFormer give contact with other objects and the floor, history, step size, long-rollout training; read from the TeX already in references/ (rico, rigidformer). Among papers read, none trains a rigid learned simulator at 12 fps (step 20 of 240 fps); no separate web search for it yet.
- 20 Dec 2026: what "4D anything" may be (4DAnything 2612.02443, read; Any4D 2512.10935 reconstruction; Any4D 2511.18746 generation) and auto-rigging leaders (SkinTokens/TokenRig, Puppeteer, UniRig, MagicArticulate, RigAnything); repos checked with gh, papers not read.

## 20 Dec 2026: an engine step plus a learned fix, with object properties corrected from the prediction error

Question: 2025-26 state of the art for forecasting rigid objects with a physics step plus a learned correction, the properties (mass, friction, bounce, a latent) corrected from prediction error as system identification from video.
How: three sonnet agents on arXiv, Semantic Scholar, GitHub. TeX read: PaletteSim 2611.38697 (method, sysid, Table rollout-surface, read here too), NeRD 2508.15755, Few-shot neural differentiable simulator 2603.06218, RiCo, PersistGS 2606.03479, MOSIV 2603.06022, Physics-constrained Real2Sim 2602.12633, Kandukuri 2309.15703, IPE 2612.06280, AP-SysID 2612.07122, PhysCoder, Δynamics, VideoPhysEdit. arXiv HTML only: Vysics, PIN-WM, DiffMJX, RigPI.
Found: three forms. (1) Gradient through a differentiable engine, per video (PersistGS, PIN-WM, DiffMJX, Kandukuri as an EKF): all per scene, mostly one object, and every one reports contact gradients as a problem (DiffMJX wrong-sign penalty gradients; PersistGS had to smooth Newton's friction, about 50x gradient; Real2Sim unstable when contacts are coupled; Vysics avoids simulator gradients). (2) A learned step on a coded part: PaletteSim (coded free motion plus learned anchor correction; mass, friction, restitution as inputs; properties and a 2-D latent fitted by CEM with weights frozen; w/o free motion MOVi-A 31.07 to 70.14 cm), NeRD (engine collision detection, learned solver; real tosses 0.018 vs hand-tuned Warp 0.036 m). (3) A learned online update: only AP-SysID, robot pushing one planar object. Feed-forward property estimators (IPE) give properties per pixel in one pass, no dynamics.
Not found: a 2025-26 paper that compares identified engine, engine plus residual and a fully learned simulator on the same rigid data; any learned per-error property update for multi-object rigid video; code for PaletteSim's repo (page only), PIN-WM, AP-SysID.
Not checked: BayesSim and PBPF follow-ups; full cited-by lists; RigPI, D-REX, MotionCore beyond snippets; PhysDuo 2612.16958.

## 20 Dec 2026: completing a partial 3D observation into a TRELLIS-style sparse latent, and small fast denoisers

Question: how the 2025-26 leaders complete partial geometry into TRELLIS-style cells and per-cell numbers: what makes the cells, what makes the numbers, how the partial input conditions them, size, steps, time, code; and whether a small denoiser is trained from scratch or started from TRELLIS weights.
How: three sonnet agents on arXiv (search and API), Semantic Scholar, GitHub; gh for repos. TeX read: AnchorComplete 2611.03228, GenComplete 2612.09978, Complete3D 2612.03578, FORGE3D 2612.18731, FlowObject 2606.19019, Affostruction 2601.09211, InvisiSplat 2612.00753, Points-to-3D, LaS-Comp, SpaceControl, TENON, Amodal3R, MM-TRELLIS, the SAM 3D test-time paper 2609.10531, 3D-Fixer (methods, supplement, experiments), Channel Match 2610.15321 (tab:main, tab:speed), SAM 3D Objects supplement (shortcut distillation), DiffComplete 2306.16329 (tab:fusion_opr). Abstract only: MDT-dist 2509.04406, Sprint3D 2611.16701.
Found: every trained method starts from TRELLIS or TRELLIS.2 weights (full fine-tune: AnchorComplete, FORGE3D, Points-to-3D, TENON, Amodal3R; LoRA 8: GenComplete, Complete3D; frozen base plus branch: 3D-Fixer) and encodes the partial input with TRELLIS's frozen encoders. The seen latent enters as input channels with a mask, as the starting sample, or both (AnchorComplete, FORGE3D, Points-to-3D); none re-imposes it every step. AnchorComplete's ablation: local injection beats cross-attention tokens. Free and unknown evidence channels (GenComplete, Complete3D) help unseen parts. Training-free methods (LaS-Comp, SpaceControl, FlowObject, MM-TRELLIS) take 35 s or more. Few-step distillation of TRELLIS flows to 1 to 4 steps: MDT-dist, Channel Match, SAM 3D shortcut. DiffComplete: concat or addition beats cross-attention for a dense control branch (l1 0.07 vs 0.12).
Not found: a small denoiser trained from scratch in TRELLIS's latent on a small dataset (Affostruction trains the TRELLIS architecture from scratch, but on a large set, and outputs affordance); code for AnchorComplete, FORGE3D, FlowObject.
Not checked: SCube, LT3SD, SC-Diff, Hunyuan3D-Omni's point branch; UniLat3D and XCube numbers; Sprint3D beyond its README; Channel Match code; GenRecon paper.

## 20 Dec 2026: the static scene from one moving camera for physics (collision geometry, gravity, static/dynamic split, use in dynamics)

Question: what 2025-26 real-to-sim and video-to-game works do for the static scene from one moving camera: collision geometry (planes, fused TSDF mesh, Gaussians to mesh, convex pieces), gravity, split from moving objects, and how a learned dynamics model or an engine uses it.
How: three sonnet agents on arXiv (API rate-limited after about 10 queries), GitHub; TeX read: CRISP 2512.14696, VideoMimic 2505.03729, Video2Game 2404.09833, Vid2Sim 2501.06693, AHa-3D, GRASE, Harness4D, Agentic Real2Sim, PhysGen3D, WonderPlay, DreMa, NeRD, Real-is-Sim, GWM, ORD-WM, GeoReact; skimmed CHASER, EgoMo3R, GravHMR, CalibAnyView; our own summaries of FIGNet, SDF-Sim, RiCo, RigidFormer, GNS.
Found: colliders are either a few planes or cuboids (CRISP, AHa-3D, GRASE, Support2Sim, DreMa) or one fused mesh (VideoMimic NKSR, Vid2Sim TSDF from Gaussians, Video2Game marching cubes with convex-polygon colliders, PhysGen3D). CRISP alone measures the choice: planes 93.1% sim success at 23K FPS against TSDF 75.9% at 15K and NKSR 79.3% at 16K. Gravity from GeoCalib (VideoMimic frame 1, GravHMR every 5th frame through camera rotations, near true gravity on EMDB-2) or the RANSAC ground normal (Support2Sim). Split: masks of the mover plus depth-gradient or residual filtering; moving points leaking into the static mesh is the named failure (VideoMimic). Learned simulators see the static scene as kinematic faces (FIGNet), another SDF object (SDF-Sim), a ground plane (RiCo, RigidFormer), or a fixed token (ORD-WM); NeRD leaves collision detection to the engine.
Not found: a learned rigid dynamics model trained with static geometry rebuilt from video; any ablation of the static scene in a learned rigid simulator; gravity angle errors of GeoCalib against CalibAnyView on video.
Not checked: PhysTwin static handling, SplatSim, RoboGSim, Robo-GS, ACDC, HoloScene, URDFormer, MILo, GOF, 2DGS meshing, PhysGen, PhysMotion, PIN-WM, PaletteSim floor; titles only: RoboSimReady 2612.00957, ARGO 2612.01946, VibeShaping 2612.11034, Lab2Sim 2611.33705, Agentic RSR 2610.10479, GOFish 2610.37818, KitchenTwin 2603.24684, EMBODY 2612.10702, CoAct 2612.17010.

## 21 Dec 2026: a small fast denoiser that completes a partial 3D grid with no learned latent

Question: for completing one object's partial depth grid into a whole shape with a small generative model (millions of weights, seconds): representation, network, conditioning, few-step sampling, keeping the seen part exact.
How: three sonnet agents (explicit-grid diffusion; partial-depth object completion 2025-26; few-step and keeping seen), arXiv TeX, web and GitHub search. TeX read: DiffComplete, XCube, OctFusion, LAS-Diffusion, SC-Diff, LT3SD, JoVox 2611.10690, DinoComplete 2605.26949, Humt 2511.11074, MGPC 2601.03660, Zakeri WACV 2026 (CVF PDF), RecGen 2604.27106 (again), ScoreLiDAR, Distillation-DPO, LiDPM, CloudDiffusion, FlowSSC, LaS-Comp ablation; DiffComplete and DinoComplete numbers checked by me in the TeX.
Found: latent-free and small is DiffComplete (dense 32³ TSDF, U-Net plus control branch, 100 steps) and LAS-Diffusion (64³ occupancy then SDF on occupied 128³ cells, 57M); the 2025-26 shape generators are large or latent (JoVox 1.54B, DVD 550M, TRELLIS family). Conditioning by addition or concat beats cross-attention (DiffComplete tab:fusion_opr); trained conditioning beats inference-only replacement (RePaint-3D l1 0.266 vs 0.053). No paper keeps the seen part exact by construction; none compares replacement, conditioning and SDEdit cleanly. Few steps: distillation (ScoreLiDAR, Distillation-DPO) keeps 4 to 8 steps at teacher quality, 1 to 2 lose; shortcut flow matching (FlowSSC) gets 1 step. Small deterministic regressors (DinoComplete 26M, 29 ms; Zakeri; MGPC) match or beat diffusion on mean error; Humt: one generative sample no better than regression. Per-cell uncertainty input worth 0.11 IoU (Zakeri).
Not checked: SymmFusion, TOSC 2601.05499, Simba 2511.16161, OctGrow 2612.12698, Seen2Scene 2603.28548, LiNeXt, RealDiff, EditSSC, BridgeShape; Semantic Scholar; no code run, no parameter count for DiffComplete.

## 21 Dec 2026: fast, lightweight image-to-3D and partial-shape completion with good hidden sides

Question: is image-to-3D or depth-to-whole-shape possible at small size and sub-second speed with good hidden sides; how the fast ones get there (distillation, pretrained latent plus small denoiser, few-step, feed-forward, retrieval); why our 6.5M from-scratch 64³ net (7K objects) plateaus at train IoU equal to val.
How: two sonnet agents, web search, arXiv TeX, HF model cards, GitHub READMEs. TeX read: SF3D 2408.00653 (with SPAR3D 2501.04689), TripoSR 2403.02151, FlashVDM 2503.16302, Sprint3D 2611.16701, TRELLIS 2412.01506 (ablation_scale), TripoSG 2502.06608 (scaling ablation), G3PT 2409.06322, Memorization in 3D shape generation 2512.23628, Benefit from Reference 2507.14485, PartRAG 2602.17033, SAM 3D Objects distillation appendix and comparison table. Checked by me in the TeX: SF3D 3d_comparison, FlashVDM cmp_dit, LaRI tab:pretrain, SAM 3D table_comparison_metrics.
Found: every fast model with good hidden sides is big (0.6B to 2B) and fast by feed-forward regression (TripoSR, SF3D, SPAR3D, under 1 s) or by few-step distillation plus a faster decoder on a big latent model (FlashVDM about 1 s, SAM 3D shortcut 1 to 4 steps, MDT-dist, Channel Match), or by pipeline engineering (Sprint3D). No paper distils TRELLIS, Hunyuan3D or SAM 3D into a small network; the closest is DinoComplete's student that predicts DINOv3 features from the TSDF (26M, IoU 66.1 to 70.1). Retrieval adds 5 to 7% CD on top of a trained net, not a replacement. Pretraining matters most for small data: LaRI on 16K objects, no pretrained weights GSO CD 0.070 vs DINOv2 0.025 (tab:pretrain). Small shape generators fail on train and test alike (Memorization paper, 80M on 50K objects). Data beats resolution in TripoSG's ablation.
Not found: a scaling study at about 10M weights or 10K objects; a small (under 50M) model with good hidden sides on Objaverse-type objects; feature or knowledge distillation of a 3D generator into a small net.
Not checked: LGM and InstantMesh papers themselves; Hunyuan3D-2mini turbo time per GPU; AssetGen 2605.26137, RGB-D sub-second mesh 2512.24428, MeRM 2611.35307, GeoFusionLRM 2602.14119, 2603.21295 (snippets only); TRELLIS.2 and Hunyuan3D data ablations; G3PT figure values.

## 21 Dec 2026: the same job in 2D (amodal completion, one-image novel view) and the trusted image-to-3D models, drawn

Question: which image-to-whole-shape models are trusted and good now, drawn as architectures; and the state of the art in the simpler 2D versions (fill in a hidden object; see an object from the other side), to compare with the 3D ones.
How: the 3D picks from our own summaries (SAM 3D, TRELLIS.2, LaRI) plus TeX of Hunyuan3D-Omni 2509.21245 and SPAR3D 2501.04689; two sonnet agents for 2D (amodal completion; one-image NVS), web and GitHub search, arXiv TeX of GEODE 2612.01731, tuning-free 2503.18947, SEVA 2503.14489, LVSM 2410.17242; the export.arxiv.org API returned nothing, so no listing sweep.
Found: in amodal completion no 2025-26 model clearly beats pix2gestalt with weights and a rerun by others; GEODE has the best numbers (no code), the tuning-free inpainting method wins out of domain only. In one-image NVS SEVA is on par with SV3D at one input; LVSM is the regression reference but untested at one image and cannot make up unseen regions; OrbitNVS has the best numbers with no weights. Shared with 3D: shape first then detail (GEODE, TRELLIS, SAM 3D), pairs made by hiding on purpose (pix2gestalt, SAM 3D), dense conditioning, a big pretrained generator as the start.
Not found: any of these 2D models run on video or given depth.
Not checked: NAMVIS 2610.04722, ARSS 2509.23008, One-Shot Refiner 2601.14161, Efficient-LVSM, From Rays to Projections 2601.05116, JiT-LVSM, EscherNet; the full text of 2610.38349.

## 22 Dec 2026: review of the "proposed: one network" design (Pi4 trunk, layers head, object decoder, fuse)

Question: for each part, how 2025-26 work does it; where ours differs without a reason; works that tried something like it and failed; close projects that do most of it.
How: our summaries first (lari, layered_geometry, 4rrow, sm4rt, moca4d, wildtrack3d, phystate, pi4, videomt, eomt, dvispp, panst3r, loci_looped, four_anything, aion, palettesim, gen_points, ricola); two sonnet agents on the web (6 searches for close projects; failure modes: rotation regression from queries, mean collapse when hidden, video Hungarian queries, frozen against tuned 3D backbones).
Found: no paper does the whole design. New: PhyVGGT 2611.22244 (part queries on frozen VGGT, articulated only), Depth Any Seen 2609.32027 (layered depths with a multi-Bernoulli presence loss), T6D-Direct 2109.10948 (pose out of the Hungarian cost is better), DVIS++ Tables VII and X (denoising against ID swaps 32.8 to 36.5 AP on OVIS), Tracking the Unseen 2609.17427 Appendix B Table 7 (Kalman best ADE and ID switches, learned predictors better MOTA; small 2D test).
Not found: a frozen-against-tuned test for hidden geometry on a 3D backbone; one query per object over all frames against per frame; numbers on mean collapse in point tracking.
Not checked: PhyVGGT, ObjectForesight 2601.05237, MOTPose 2403.09309, AGT 2612.12136 beyond abstracts; PoET numbers; Fin3R and 2511.22686 beyond snippets.

## 22 Dec 2026: Pi4 key points and its training recipe, against our pi4_layers fine-tune

Question: why one looped block pair, fixed or varying pass count, Pi4's recipe (lr, schedule, clipping, losses, data, views), and how it adds heads.
How: Pi4 TeX already here (design_lessons, training_data, training_mixture, method losses) and repo (decoder.py, layers.py); gate buffers checked on the weights on omen; arXiv TeX of DVLT 2605.30215; VGGT TeX and VGGT GitHub training/config/default.yaml; PyTorch OneCycleLR docs (Context7).
Found: Pi4 trains with 8 to 16 passes, tests with 16; DVLT gives the shared against distinct ablation; Pi4 states no warmup or clipping; VGGT's fine-tune config clips per module (aggregator, depth, camera, each 1.0), 5% warmup then cosine, lr 5e-5, aggregator frozen by default.
Not checked: Pi4's earlier-stage lrs (only the final stage is stated); any paper fine-tuning a looped decoder with a new head.

## 22 Dec 2026: closest projects, 18 to 21 Dec

Question: new papers, code and priors close to ours since the 19 Dec search (video to 4D or physics scene, 3D tracking with forecasting, amodal or layered depth and back surfaces, object shape from video with priors, Pi4/VGGT/DA3-style feed-forward 4D).
How: arXiv cs.CV past-week listing (15 to 21 Dec, 1,283 entries) filtered by title words; arXiv API abstract queries sorted by date (amodal or layered depth or back surface, 3D point tracking, point tracking with forecast, physics engine from video, sim-ready or real-to-sim, dynamic VGGT/Pi3, feed-forward 4D tracking, object-centric 4D, amodal 3D video); Semantic Scholar citations of Pi4 (then rate-limited); 3 web searches; gh repo search for repos made after 12 Dec. TeX read for MapSplat (method, experiments, tables, discussion) and Recall4D (analysis, method, setup, results, tab1).
New: MapSplat 2612.25145 (frozen MapAnything, Gaussians supervised only by rendered depth at held-out views, predicts hidden surfaces; trunk tuning hurts), Recall4D 2611.33655 (long-video 4D error is forgetting of unseen points, not drift; persistent static state plus anchors), LoopMap 2612.10865, SCALE4D 2611.35119, ActionMeshV2 2612.29558, TransLayers 2612.01792, AMoMo 2612.29449, IGGLoop 2611.41178, Contact CO. 2612.31204, ExecWorld 2612.31059. Seen, not kept: ScopeFact-Amodal 2612.22060 (2D amodal masks), WorldMirror 3 2612.30758, OpenVGL 2612.27228, SampleVGGT 2612.29870, Delta3R 2612.31363, LoopVGGT 2611.38227 (training-free looping of five backbones), EnactPhys 2612.29952, PhysEvent 2612.30109, Fast-SAM3Dv2 2612.25956 (training-free SAM 3D speed-up), Pantin 2612.27679, JODY 2612.24861, TORVIC (already listed), SnookerBench 2612.28594, Ego2Robot 2612.28251, MonoCatch 2612.26945, 4DSplatTracker 2612.31825.
Not checked: papers posted 22 Dec; cs.GR and cs.RO papers not cross-listed to cs.CV; full Pi4 cited-by list (rate-limited); MapSplat supplement and code; OpenReview.

## 22 Dec 2026: object queries through a video, and each object's rigid motion

Question: how the 2025 and 2026 leaders train these two so they carry over to new clips, against our object decoder (280 clips, val mask IoU 0.53, move error 0.39).
How: references/ first; three web searches (feed-forward 4D with instance queries and SE(3); instance heads on frozen VGGT or Pi3; rigid motion by Kabsch from point maps); TeX of SegVGGT, Entity3R, Flow4RT, IGGT4D, PhyVGGT, MoSE3, MoCA4D, SM4RT; training code or configs of SM4RT, PanSt3R, Mask2Former-VIS, VidEoMT, IGGT4D; MoSE3's fit code.
Found: the nearest works on Kubric with a frozen backbone use about 5,700 to 6,000 clips; Entity3R loses 7 VEQ at a quarter of its data and 8 frozen; MoSE3 and PhyVGGT find a fit on points better than direct regression, though SM4RT and MoCA4D regress; masked attention or attention alignment guides queries.
Not found: any test near 280 clips; an ablation of augmentation; an ablation of motion about the object's centre against the camera's origin. SegVGGT (inside the backbone) and Entity3R (after it) disagree on where queries belong.
Not checked: code of Entity3R, Flow4RT, MoCA4D; IGGLoop beyond a skim; IGGT 2510.22706; 2605.31595.

## 22 Dec 2026: depth that comes from knowing the objects

Question: is there a network that recognises the objects first, places their shapes, and gets the scene's depth map from them (depth from object, not object from depth)?
How: references/, about eight web searches, TeX of six papers.
Found: none does it whole for a scene. UniPR goes image to object shape codes, never making a depth map, stereo tabletop. OCH3R predicts both side by side; its object heads help depth. World Tracing predicts seen and hidden together; level with depth models on real photos. Scenes as Objects and RaySt3R start from depth. Thin things: MoGe-3 and SurGe credit the decoder, Depth Pro 2 data, resolution and loss; none credits object knowledge.
Not checked: older render-and-compare work, driving models with shape codes, code of OCH3R and Scenes as Objects.

## 22 Dec 2026: feeding a decoder its own output, does it beat one pass

Question: does giving a network its own (rendered) output back beat one pass, also against the same compute; decoder only or the backbone too; do 2025 and 2026 object or scene models do it?
How: references/ first; five web searches; tables from the TeX of ReSplat, LoopT3, LoopMap, PyMAF, Mask2Former, Deformable DETR, Cascade R-CNN, IEF; text of MUSt3R, IGGLoop, OCH3R, FIRE3D, LSRM, SAM 3D Objects by grep.
Found: it helps when the feedback brings something new (the difference to the input image, or a new place to look); re-showing the same thing gives little or nothing. LoopMap: looping the heads alone gains nothing, looping the backbone does. The object models checked use no render feedback.
Not found: any test of our exact case, a slot decoder given its own rendered depth and object ids.
Not checked: iLRM (2507.23277) beyond its tables, which hold no feedback control; code of any of these.

## 23 Dec 2026: standard outputs, losses and training tricks ours lacks

Question: part by part (depth, camera, outlines, matching, shape, place, turn, size, path, real or empty), what the 2025 and 2026 leaders output and how they train it, against versions 5 and 7 in genpoint3d/model/fourd.
How: references/ only, no new web search: TeX of DA3, Pi4, SAM 3, OCH3R; code or configs of Mask2Former, EoMT, VidEoMT, SAM 2, SAM 3, D-FINE, CoTracker3, Pi4, DA3; all our model files.
Found: missing in ours and common in theirs: loss on every decoder layer with weights 2 / 5 / 5 and no-object 0.1 (Mask2Former, VidEoMT, EoMT); masked attention; depth confidence (DA3 eq. loss, D_c |error| - lambda log D_c) and a depth gradient loss; visible or present per frame (SAM 2, CoTracker3); camera loss over all pairs (Pi4 method and design_lessons); per-pixel object coordinates in 64 bins, which also deals with symmetric objects (OCH3R 4_method); loss weights learned by uncertainty (OCH3R supplement).
Not found: an ablation of loss on every layer alone; any of these tested on a few thousand clips with our kind of slots.
Not checked: training code of DA3 and Pi4 (not released in our clones); how pose leaders of 2026 output a certainty for the turn.

## 23 Dec 2026: is our training recipe weird, for quick tests and for the real training

Question: against how people normally do it, what is odd in genpoint3d/model/fourd/objects.py train() (batch, rate and its decay, warmup, gradient cutting, weight decay, normalising, sizes), first for overfits, then for the real training?
How: Karpathy's recipe, Google's playbook, Full Stack Deep Learning lecture 7; configs or supplements in references/ of Mask2Former, EoMT, VidEoMT, SAM 2, SAM 3, D-FINE, Pi4, DA3, OCH3R, Entity3R, SegVGGT, SM4RT, IGGT4D, PanSt3R; our results.tsv.
Found: quick tests: one fixed batch, constant rate, one part at a time, cut gradients only just above their usual size (over half the steps cut is extremely aggressive, Google); ours draws clips at random, decays to 0, teaches all at once and cuts every step. Real training: warmup then decay, weight decay about 0.05, several clips a step, pretrained part at a third to a twentieth of the new part's rate, bf16, notes normalised before the head (Pi4 motion.py:185, DA3 dpt.py), finer or several levels for masks (EoMT is the exception).
Not found: a guide or paper that says which of these holds our five-clip overfit at 0.697.
Not checked: whether a LayerNorm on Pi4's notes, a fixed batch or a looser cut helps in our code.

## 23 Dec 2026: one still image, objects plus the scene, and depth that knows objects

Question: in one pass, without given masks, who outputs whole objects plus the rest of the scene and how are they paired; does knowing objects' shapes make depth better, above all on thin things; did DA3 test depth with segmentation?
How: references/ first (DA3, Depth Anything v1, OCH3R, LaRI, NOVA3R, World Tracing, SurGe, MoGe-3), then web searches; TeX, PDF text, model card and repos of the new ones.
Found: Uni-3D, BUOL, Dahnert, NVPanoptix-3D (voxels; queries with matching, or grouping by centres); LaRI and World Tracing (layers per pixel, no objects apart); OCH3R (coordinates per pixel). OCH3R has the one clean depth gain. DA3 did not test it; Depth Anything v1 section 3.3 did, with class names. Answers in uni3d/summary.md and aux_depth/summary.md.
Not found: any depth score on poles or trees with and without object knowledge; layers per pixel together with object coordinates; any of these trained on 8 GB.
Not checked: RoSAMDepth, InstanceDepth, X-PDNet, MTV, 2602.05330, Amodal Depth Anything; plane models beyond abstracts (ZeroPlane 2506.02493, PlaneRAS).

## 23 Dec 2026: fine-tuning a looped trunk, the loss for local shape, depth as centre plus offset

Question: what rate, clip and warm-up do Pi4, Pi3, VGGT and DA3 fine-tunes use; is a log-depth gradient loss enough or are MoGe's spheres what matters; who predicts depth as an object's middle plus offset times size, shared by votes, and did depth get better?
How: TeX in references/ and new (MoGe-1, P3Depth, PlaneRCNN, PlaneTR, DID-M3D, RoSAMDepth), InstanceDepth's PDF text, training configs of Pi3 and VGGT, web searches.
Found: trunks at 5e-6 to 5e-5 or frozen, new parts about 1e-4; the gradient loss is the stronger one for surfaces and the spheres for position, the leaders use both; P3Depth's gain is from sharing. Answers in moge1/summary.md and p3depth/summary.md.
Not found: a paper blaming the loop for instability; freezing only norms or gates; gradient alone against spheres alone; middle plus offset times size scored against plain depth.
Not checked: Fin3R 2511.22429, FlashVGGT 2512.01540 and VG3T 2512.05988 beyond search results; ZeroPlane 2506.02493, PlaneRAS.

## 23 Dec 2026: pixels voting for their object, and small objects

Question: how do per-pixel voting, object-coordinate and bottom-up instance methods with code weight small objects, predict size, at what resolution, with what grouping; does one do our whole object head better?
How: code of SpatialEmbeddings, EmbedSeg, Panoptic-DeepLab, Boxer's model file; TeX of those by Neven and Dille, OCH3R, WildDet3D, Boxer; web searches for 2025 and 2026 ones.
Found: each object counts once (mean per object) in SpatialEmbeddings, EmbedSeg, Dille, and per box in WildDet3D and Boxer; the grouping radius is learned per object. Answer in spatial_emb/summary.md.
Not found: code that does middle, place on the object, size and depth together by voting; code of OCH3R or Dille; an ablation of the per-object weighting alone; 1 / sqrt(pixels) in any of them.
Not checked: CuTR and MoCA3D beyond search results; WildDet3D's code; nothing was run.

## 23 Dec 2026: keeping depth edges and thin things sharp, and whether objects help

Question: what do the 2025 and 2026 leaders do that measurably keeps thin things and depth edges sharp from one image; has anyone shown that knowing the object sharpens depth edges by letting a pixel pick object or background; what is the standard boundary score?
How: TeX of Depth Pro 2, MoGe-2, MoGe-3, SurGe, MDA, MoE3D, InfiniDepth, Pixel-Perfect Depth, Kim 2022, MoDOT, SHED; code of Depth Pro's and MoGe's score and MDA's head; three web searches on masks and depth edges.
Found: several depths trained as a mixture and picked, not averaged (MDA); resolution, clean labels and gradient losses for boundary F1; Kim 2022 is the only direct test of the pick with a mask. Answer in mda/summary.md.
Not found: an object head in the same network with the pick, scored at depth edges; a score for thin objects with and without objects known; mixture depth on a small model.
Not checked: memory on 8 GB, nothing was run; SharpDepth's numbers.

## 23 Dec 2026: why poles bend in feed-forward depth, and synthetic street videos with poles

Question: who studied why feed-forward depth bends or melts thin objects, and what fixed it, in numbers; which free synthetic videos have poles with true depth, camera and object masks, with ids over time and motion?
How: references/ first (SurGe, MoGe-3, MDA, Depth Pro 2), web searches, TeX of VisTa3D, DDOS, UCorr, Fin3R, HD-VGGT, RealDriveSim, SEED4D, R3ST; dataset pages; CARLA's Tagger.cpp; 9 mask pairs of RealDriveSim read from its small archive over the network.
Found: SurGe blames the convolutional decoder and the averaged loss; MoGe-3's 3D refiner has the largest gain on a thin mask. RealDriveSim is the one ready street set with an id per pole. CARLA's code writes class plus 16 bits of an actor id into its instance image, so a pole placed as its own actor would have its own id. Answers in surge/summary.md and the README data table.
Not found: anyone showing that missing object knowledge is the cause; a per-object loss or an object prior scored on thin things; a test of street poles on Pi4, or of DA3 beyond MoGe-3's thin mask.
Not checked: SYNTHIA, ParallelDomain-4D; SHIFT's poses and data licence; masks in SEED4D's dynamic part; whether CARLA's towns place each pole as its own actor.

## 23 Dec 2026: features that hold both the kind and which object, and whether that helps depth

Question: how do EPS3D, UNITE, X-Distill and the newest 2026 work give a pixel both the kind of thing and which one, and does it make depth better, on thin things too?
How: TeX of those three, IGGT, FF3R, RoSAMDepth, He 2023, MGNiceNet, MINDI; web searches for 2026 ones.
Found: the split is common, and MINDI (December 2026) is the idea exactly, on DINO. Depth gains with and without are small (about 0.4 to 5% of AbsRel, 11% in one table of He 2023); depth per object gives more (He 2023, 22%). Answer in mindi/summary.md.
Not found: a score on poles or thin things with and without; a multi-view network tested on depth with and without the which-object loss alone; MINDI-like features used for depth.
Not checked: 2511.14238, 2510.09320, UniScene 2612.10796, UniT 2605.21131, MonoDVPS beyond search results; the code of EPS3D and IGGT.

## 23 Dec 2026: which form of shape when a network makes it in one pass and it is drawn as depth

Question: distance field, Gaussians or surfels, points, mesh or simple solids for one shape per object over a street video, drawn back as depth; which works and fails on poles 2 to 5 px wide; what has training code?
How: references/ first (MapSplat, 6DOPE-GS, IGGLoop, MDA, layered_refine), web searches, TeX of EVolSplat4D and the object parts of IGGLoop and PointForward, READMEs and file lists of the repos.
Found: Gaussians are the usual form. One set in the object's own frame plus a pose per frame: EVolSplat4D, PointForward (boxes given in both). MapSplat is the one read where drawn depth alone teaches the network (static, a Gaussian per pixel). Training code out: MapSplat (Apache-2.0), EVolSplat4D, DGGT, SuperDec (MIT).
Not found: any score on poles or thin things for any of these forms made in one pass; one whole shape per object with no boxes given, taught by drawn depth alone.
Not checked: thin claims of 2DGS, Slender3D and superquadric splatting beyond search results (all fitted per scene); code beyond READMEs and file lists; memory on 8 GB; nothing was run.

## 23 Dec 2026: sharp outlines of small and thin objects from a ViT with 16 px patches

Question: what is the standard cheap way of the best 2025 and 2026 segmentation models?
How: references/ first (SAM 2, SAM 3, Mask2Former, EoMT), web searches, TeX of ViTMatte, ViT-Adapter, DEIMv2, DINOv3, AnyUp, NAF, JAFAR, LoftUp, UPLiFT; code of ViTMatte's and DEIMv2's picture branch.
Found: small convolutions on the picture, joined at each upsampling step. The gain on small objects is small where measured (about 1 AP). Table in vitmatte/summary.md. Our own test on MOVi (segmentation_reader_fixes) was already wired this way and gained nothing.
Not found: a with and without number for SAM 2's skips; boundary scores or thin objects with and without the picture; any of it on geometry notes such as Pi4's.
Not checked: PointRend's and other point refinement's own tables, SAM 2's licence for reuse of parts, Dino U-Net, ViT-Up 2606.14024, dinov3.seg beyond search results; memory on 8 GB; nothing was run.

## 24 Dec 2026: how others teach a map of which object each pixel is

Question: Mask2Former's exact point sampling; tags with grouping or one query per object in the 2025 and 2026 leaders; what most likely holds our map back on unseen streets?
How: references/ first (Entity3R, IGGT, IGGT4D, UNITE, SegVGGT, VidEoMT), 3 web searches, TeX of FAST3DIS, code of Mask2Former, PointRend's sampling and IGGT4D's loss and grouping, our own rows in results.tsv.
Found: the video leaders use queries; tags with grouping live on only in feed-forward 3D and 4D. Entity3R tests both on the same data: Waymo 31.1 with tags, 40.3 with queries; a 1024 px branch is worth more there, 27.9 to 40.3. Our tag loss is IGGT4D's, so it is not the difference. Mask2Former's point loss saves memory and adds no accuracy.
Not found: a score by object size or at outlines for tags against queries; the larger picture tested apart from the second encoder.
Not checked: DVIS++ and its 2026 followers beyond search results; Entity3R's code; nothing was run.

## 24 Dec 2026: how the fast leaders find every object

Question: picture size, mask size, edges, number of slots and what happens past it, speed, score by size; slots started from the picture; what fits a 512x256 brain and hundreds of objects.
How: references/ first (EoMT, VidEoMT, YOLO26, Mask2Former, Entity3R), web searches, TeX of RF-DETR, GTR, EdgeCrafter, Mask DINO, EdgeTAM, IPFormer, DQ-DETR, BUTR; code of RF-DETR-Seg's and YOLO26's mask heads.
Found: one recipe in the fast ones: about 640 px, 100 to 300 queries from the top-scoring picture tokens, one map resized to 1/4, a small convolution, a dot. Nothing special for edges. A larger picture is what lifts small objects. The query count can be set from the summed token scores (BUTR).
Not found: exactly one slot per group already found, in 2D; any of these with masks and several hundred objects per picture; a light picture branch at a larger size beside a small brain, tested apart from a second full encoder.
Not checked: GTR's code; IPFormer beyond its proposal table (3D completion, thing PQ 1.76 to 2.09 with proposals from the picture); SegFS 2607.00124, RAQG 2310.15725, CLUSTSEG 2305.02187, SGIFormer 2407.11564 beyond search results; nothing was run.

## 24 Dec 2026: stuff beside things, and small against big, in the map's loss

Question: do the leaders teach trees, houses, road and sky with the same loss as cars, by kind only, left out, or weighted; how do small things keep their weight?
How: references/ first (Mask2Former, EoMT, VidEoMT, DVIS-DAQ, IGGT4D, Entity3R, FAST3DIS, EPS3D), web searches, TeX of MaX-DeepLab, PanSt3R, Pano3D, Contrastive Lift, Lovasz panoptic; code of kMaX, deeplab2 and Panoptic-DeepLab; our own one_brain.py.
Found: with queries, the same loss, averaged per mask. With tags, either stuff is left out and named by a kind per pixel, or pixels are drawn by one over their mask's area. Table in kmax/summary.md.
Not found: the area sampling tested on and off; stuff in against out of a tag loss in a 2025 or 2026 video paper.
Not checked: CIAE 2009.13342 beyond search results; nothing was run.

## 24 Dec 2026: how others stop a third group at an edge, and one object torn inside

Question: what in the loss, upsampling or grouping stops in-between tags from forming their own group; what do the leaders share that keeps one object whole; which of it works with a frozen brain?
How: references/ first (Entity3R, SegVGGT, PanSt3R, FAST3DIS, IGGT4D, UNITE, MDA), 4 web searches, TeX of UniC-Lift, GARField, Recurrent Pixel Embedding by search; our own rows in results.tsv. Cut short when asked to hand back.
Found: queries with one-to-one matching, in every 2026 leader read that dropped grouping. Tags against queries is measured once (Entity3R). Edges in tag models: outline triplets (UniC-Lift), leftovers to the nearest group (GARField). Numbers in uniclift/summary.md.
Not found: a paper that measures in-between tags forming their own group; a score for one object torn inside.
Not checked: SAPA 2209.12866, object-aware embedding 2004.09821, InstaScene 2507.08416, OpenSplat3D 2506.07697, Vision Banana 2604.20329 (downloaded, not read); the seed maps of SpatialEmbeddings and EmbedSeg for this question; learned merging of pieces; the upsamplers; nothing was run.

## 25 Dec 2026: closest projects, 22 to 24 Dec

Question: new papers, code and priors close to ours since the 22 Dec search, above all on depth of moving things that wobbles, whole objects too near or far, and objects torn in two.
How: arXiv cs.CV listings of 22, 23 and 24 Dec (847 entries), and the past week of cs.RO, cs.GR and part of cs.LG, filtered by title words; 22 arXiv API abstract queries sorted by date (3D point tracking, video depth with moving objects, per-object scale, over-segmentation in video, object-centric 4D, physics engine or simulation-ready from video, VGGT or Pi3 or DA3 with instances, amodal 3D video, rigid motion, forecasting), which also turned up older ones we had missed; 2 web searches; gh repo search for repos made after 20 Dec; about 40 abstracts. TeX read in part for HO4RT, CoWTracker2, PURE, ReSegMap, Memor, DVPSFormer, AnyCo, Seeing Behind the Frames, Motion- and Gravity-Aware (how much is in each summary or row).
New: HO4RT 2612.32264, CoWTracker2 2612.37752, ReSegMap 2612.34265, Memor 2612.38632, AnyCo 2612.34247, SlotCommit 2612.35706; older and missed: PURE 2610.14698, DVPSFormer 2607.26165, LIST3R 2607.00375, Video2Asset 2611.09661.
Seen, not kept: Seeing Behind the Frames 2612.39658 (surfaces no frame saw, static rooms, true poses; F1 0.57, a position-only control already 0.52), Motion- and Gravity-Aware 2610.22177 (flow and gravity given only in training; Pi3 depth error 0.116 to 0.107 with flow, not split by moving things), Zoom Breaks Metric Depth 2612.32398 (single-image depth models under digital zoom; their own focal length guess explains 73% of the scale change), OrDepth 2612.32322 (layers through glass), ALBUM 2612.39740 (objects placed from a given asset library), RISE 2612.38588 (one image to an articulated scene), Dyna3 2610.01286 (training-free, DA3 and SAM 3), PersistBench 2609.20819 (objects out of view, 360 video as truth), SAM-V 2609.25490 (VGGT inside SAM, prompted), PointForward V2 2610.28120 (driving), On-Demand 4DGS 2612.32778, PixWorld4D 2612.34562, KinePart 2612.34143, SlotWorld 2612.32619, Driving-LRM 2612.35513, GoForward 2612.38685, ZIPP 2612.33552, VGGT-Confluence 2612.36944, PB-HOI 2612.35608, XM4D 2611.07902, WhereMoves 2612.36837, StateFlow 2612.31529, SAM-FoundationX 2612.29622.
Not found: a paper that scores the wobble of a moving object's depth between frames, or that corrects one distance error per whole object, in a feed-forward model.
Not checked: most of the cs.LG listing of 22 Dec and before; papers whose title hides the topic; OpenReview; citations of Pi4; web searches beyond two; MoRe 2603.05078, DynamicVGGT 2603.08254, C4G 2605.31595 and WorldFlow 2610.39278, which came up and are not in our list; the code of any of these; nothing was run.

## 25 Dec 2026: ready-made street segmentation models to score against our map

Question: the best instance or panoptic models for streets with public weights that fit 8 GB at about 512x256 to 1024x512, no training; not the heavy ones.
How: Hugging Face listings and configs, the model zoos of Mask2Former, OneFormer and EoMT, the class lists of Mapillary, ADE20K and Cityscapes, 1 web search for 2025 and 2026 models. Best first; the order is our judgement, for cars, people and poles.

| Model | Weights | Parameters | Score | Separate poles | In transformers |
|---|---|---|---|---|---|
| Mask2Former Swin-L, Mapillary | facebook/mask2former-swin-large-mapillary-vistas-panoptic | 216M | Mapillary PQ 45.5 | yes: Pole, Utility Pole, Street Light | yes |
| OneFormer Swin-L, Cityscapes | shi-labs/oneformer_cityscapes_swin_large | 219M | Cityscapes PQ 67.2, AP 45.6 | no, one pole area | yes |
| EoMT-L 640, ADE20K (2025) | tue-mps/ade20k_panoptic_eomt_large_640 | 317M | ADE20K PQ 50.6; none on streets | yes: pole | yes |
| Mask2Former Swin-T, Cityscapes, the light one | facebook/mask2former-swin-tiny-cityscapes-panoptic | about 47M (count of the instance twin) | Cityscapes PQ 63.9, AP 39.1 | no, one pole area | yes |

Found: none of the four is gated. Left out: SAM 3 (860M, gated, needs a prompt, no Cityscapes PQ or AP in its paper); OneFormer on Mapillary (Swin-L PQ 46.7, ConvNeXt-L 47.9) and OneFormer ConvNeXt-L on Cityscapes (PQ 70.1, AP 48.7), weights only for its own repo; EoMT on Cityscapes, semantic only; EoMT DINOv3, COCO only for panoptic, which has no pole class (from memory), and its weights are differences that need the DINOv3 weights; PanSR 2412.10589, made against merged and missed small objects, but its public weights are for boats (LaRS).
Not found: a 2025 or 2026 model with public street panoptic weights that beats these; any published score on torn or glued objects.
Not checked: memory at our sizes (8 GB is inferred from about 0.9 to 1.3 GB of weights); MambaPanoptic (ISPRS 2026), no official weights seen; ViT-P (Cityscapes PQ 70.8 on a leaderboard copy), weights not looked for; nothing was run.

## 25 Dec 2026: middles and arrows, or pull and push, against queries

Question: does our middles.py follow Panoptic-DeepLab, and do the 2025 and 2026 leaders still group pixels this way?
How: the paper's TeX and the detectron2 code, the TeX of MaX-DeepLab, 2408.16504 and 2605.12640, our summaries, 1 web search.
Found: panoptic_deeplab/summary.md. Same loss, but the paper gives middles to things only and learns with the whole network. Leaders use one query per mask; two papers still use middles, neither leads.
Not found: Panoptic-DeepLab's score on poles; a test of middles on stuff.
Not checked: leaderboards beyond the papers' tables; microscopy and laser-scan models, where middles and arrows may be commoner; nothing was run.

## 26 Dec 2026: drawing out a scene in 3D the way a modeller does

Question: has anyone rebuilt a scene from video as what a person makes in Blender (primitives, programs, clean meshes) instead of points; does it work on streets; how do people model?
How: references/ first (AHa-3D, 4DCodeArena, Harness4D, GRASE, PlaneRCNN, PlaneTR), web searches on scene languages, CAD programs, artist meshes, Blender agents, superquadrics, line, plane and pole maps, and how modellers work; TeX read in part for the ones with a folder; GitHub pages for code and licence.
Found: the table in README.md, Drawing a scene the way a modeller does. The strongest pick the parts first (an agent, a network or a mask) and then fit their few numbers over many frames.
Seen, abstract only: Fast SceneScript 2512.05597, CAD-Recode, CADFit 2605.01171, PrimitiveCAD 2610.08698 (CAD parts); MeshFlow 2606.04621, TriFlow 2606.20131, MeshAxiom 2611.36484 (single objects); LEGO-Anything 2609.36380, NeoWorld-3 2610.27690, ReWorldBench 2611.36206; PrITTI 2506.19117 (makes up streets, not from video).
How people model: tutorials (Adobe, Polycount) say start from a primitive, block out the big shapes, then refine by pulling out faces and edges; TEE 2601.22858 learns sequences of face extrusions, "similar to the way artists create meshes".
Not found: a one-pass model from street video to primitives or a program; a paper here that measures error along thin poles, or XD-MAP's pole position error; a formal study of how modellers think.
Not checked: supplements; the code of any of these; SceneCraft and BlenderAlchemy beyond their being the older base of the agents; nothing was run.

## 26 Dec 2026: depth as surfaces, and a fixed set of street things

Question: does giving out surfaces or primitives instead of per-pixel depth stop poles and roads bending; and what gives shapes for a fixed set of street object kinds, placed in the scene?
How: references/ first (P3Depth, SurGe, MoGe-3, XD-MAP, LiP-Map, superquadric papers, Trac3R, SAM 3D), then web searches; TeX tables read in part, code and weight pages looked at.
Found: the table in README.md, Depth or shape as surfaces, and a fixed set of street things. Surfaces help roads and walls; the plane papers drop thin things or name them as a limit. No one model does the fixed set of kinds.
Seen, abstract or search snippet only: TriSplat 2605.26115, FLAT 2606.24876, FTSplat 2603.05932, MeRM 2611.35307, Slender3D (AAAI 2026), Milano normal integration 2507.06075, Building New York City with Agents 2612.07444, SynthDrive 2509.06798; SAM 3D Body (people, code, weights on request), code page only.
Not found: any score of error along a pole for a plane or primitive method; a network giving curved pieces per patch; a test that swaps only the per-pixel output for per-patch pieces with the rest the same, apart from P3Depth.
Not checked: supplements except part of ZeroPlane's; the code of any of these; nothing was run.

## 26 Dec 2026: each pixel gives its surface, curved ones too, since P3Depth

Question: who gives a simple surface (flat, cylinder, gently curved) per pixel or per region instead of depth; how do pixels on one surface agree; what does it gain on thin things and flat ground; outdoors?
How: references/ first, arXiv API, 11 web searches; TeX of five papers in part, GeoDepth from its slides, code pages.
Found: the last six rows of the table in README.md, Depth or shape as surfaces, and a fixed set of street things.
Seen, search snippet only: MonoPlane 2411.01226, SurfelSplat 2604.08370, SuperDec 2504.00992 (from points), DualPrim 2603.16133, MonoGlass3D 2509.05599, Kluger 2403.10452, PlaneDepth 2210.01612; UrbanQGS, README only.
Not found: a network giving a quadric or cylinder per pixel or per region from pictures, with depth by the ray's hit; a score on thin things in any of these; a separate score on flat ground in the new six.
Not checked: GeoDepth's paper (download refused); point-cloud primitive networks (SPFN, ParSeNet, HPNet, known from memory); supplements beyond Q-SLAM's; nothing was run.

## 26 Dec 2026: a scene given out as a list of simple shapes, and data that stores shapes

Question: which models turn video or pictures into shapes an engine can load, unseen parts included; how are shape lists scored; which shapes are enough and how many per object; which data stores shapes or meshes, streets first?
How: references/ first, about 11 web searches and 18 arXiv queries, TeX in part of SceneScript, Fast SceneScript, Δynamics, PrITTI, SuperFit, PrimitiveAnything, Light-SQ, SuperDec, KITTI-360, SS3DM, UrbanVerse, MetaUrban; Hugging Face and GitHub pages.
Found: new rows in README.md, in Drawing a scene the way a modeller does and in Training data and generators.
Seen, abstract or snippet only: Human-in-the-loop SceneScript 2503.11806, BIMScript 2608.21447, DualPrim 2603.16133, Articulation in Prime 2605.18645, 2607.05568, survey 2612.17181; CRISP 2512.14696 (about 50 flat boxes per scene for a person to walk on), code out.
Not found: a network giving planes, cylinders and boxes, unseen parts too, for a street from video; a score on thin poles for any shape-list model; the full 120K HumanPrim.
Not checked: Structured3D and Infinigen again; SS3DM mesh names against its masks; supplements; nothing was run.

## 26 Dec 2026: which frozen reader for objects as shapes with places and turns

Question: which 2025-2026 backbone's features best give objects as 3D shapes with poses over a video from one moving camera, and is any clearly better than Pi4?
How: references/ first, arXiv API and web searches, TeX of about 16 papers in part, licence and speed pages of the repos.
Found: the table in README.md, Which frozen reader for objects as shapes with places and turns.
Seen, abstract or in part: U4DR 2612.01487 (frozen DINOv3, trained mixer, depth and camera; small one trained on a 16 GB GPU), Crossbow 2612.15486 (sharper details on frozen D4RT), Genception 2607.09024 (video generator as the base), MoCA3D 2603.19538 (frozen DINOv3, one picture, given box), SpaRRTa 2601.11729 (VGGT best with a spatial probe, not with a linear one), 2608.29929 (car make and model: DINOv3 far above depth models), MetricTrail 2611.07555.
Not found: any probe of Pi4; the same object decoder on Pi4, DA3, VGGT-Omega and DINOv3; a Pi4 row in SpatialArena; size or basic shapes read off any of these.
Not checked: licence of 4RC and of the Open-d4rt weights; supplements; nothing was run.

## 26 Dec 2026: the best learned network for a few simple solid shapes

Question: which trained, one-pass model of 2025-2026 turns an object or scene into a few simple solid shapes best, and how is it trained? Does Δynamics have code now?
How: references/ first, arXiv and web searches, GitHub; TeX of about 8 papers, the training code of SuperDec, SuperFlex and Fine-to-Coarse.
Found: SuperFlex 2607.01015 is the best with code and weights; SuperDec 2504.00992, Fine-to-Coarse Cuboid and I2CD 2610.03453 have summaries; the rest are rows in README.md, Drawing a scene the way a modeller does.
Not found: a learned version of SuperFit's shape (SuperFrustum); code for Δynamics, SuperStream's shape training, SuperDyn, SuperArt or I2CD; a direct comparison of SuperFlex and SuperFit; a learned one that takes video.
Not checked: supplements in full; nothing was run, no weights downloaded.

## How Pi4 and SuperStream were trained to give their output (27 Dec 2026)

Question: how each is trained end to end, and what in it could help train shapes in slots from video. How: their own TeX and code; no new search. Found: in superstream, pi4 and pi3 summaries. Not found: Pi4's and SuperStream's own training code (not out); any work read here that trains shapes in slots with moves straight from video. Not checked: MoGe-2, Depth Pro and VGGT-Omega sources were downloaded but are not summarised.

## An object's turn that carries to new clips, without a depth map (27 Dec 2026)

Question: how the best methods get an unseen object's turn over time from video, and why our reader does not carry over.

How: references/ first (VPT, MoSE3, PhyVGGT, MoCA4D, GoTrack, Co-op, CamTrace, DROID, COG4D, ProxyPose), then 3 web searches, then the TeX of PnP-Transformer and SALC.

Found: the turn is solved from matched points, not regressed from a summary, in nearly all of them; the depth of the points comes from the object's shape in VPT, GoTrack, Co-op and CamTrace. Direct tests of regression against a solve: VPT, MoSE3, PhyVGGT, SALC. Counter-example: MoCA4D regresses it frame to frame, but from explicit matches of the two frames.

Not found: slots that predict their own simple shapes and solve the turn from tracks on them without depth; a test of how a wrong own shape bends the solved turn over a whole clip.

Seen in the search, not read: IUP-Pose 2603.19625, MonoTracker (BMVC 2025), RGBTrack 2506.17119, 2605.18645 (articulated, superquadrics), ObjectForesight 2601.05237. No code was read.

## How D4RT gets motion that carries over, for one query per shape (27 Dec 2026)

Question: what each query reads, how time enters, what is trained, and which ablations mattered.

How: D4RT's TeX, OpenD4RT's code (found on GitHub), and our summaries of Aion, 4RROW, ARROW, PhyState and Pi4. No new web search.

Found: d4rt/summary.md. Not found: any D4RT ablation on moving things, or with a frozen encoder.

## A whole scene as shapes, no objects, one learned pass (27 Dec 2026)

Question: who looks at pictures or video and puts simple shapes for the whole scene, where the shapes come from, how they are taught, whether they move and group later, and whether parts carry over to unseen kinds.

How: references/ first, then 8 web searches, 4 arXiv API queries, 16 abstracts, and the TeX of 14 papers (some in part, see their rows).

Found: README section "A whole scene as shapes in one pass, with no notion of an object".

Not found: any work with all of it (video in, whole scene, solid shapes, no objects or masks, motion per shape, grouped later). No test of free queries, per patch and 3D anchors side by side on unseen data. No scene-level test of parts against wholes on unseen kinds.

Not checked: the street superquadric occupancy papers beyond abstracts; code of any; UniQueR's and On-Demand 4DGS's full tables.

## Made-up scenes of basic shapes as training data, and QuadricFormer (27 Dec 2026)

Question: how scenes of random primitives are made and trained on, whether it carries over to real pictures, and how QuadricFormer works.

How: references/, web searches, 6 arXiv API queries, the TeX of LRM-Zero, MegaSynth, SimpleProc and QuadricFormer, Primitive3D and RGBSQGrasp in part, and the code of Zeroverse, MegaSynth and QuadricFormer in part. Nothing downloaded or run.

Found: README section "Training on made-up scenes of basic shapes".

Not found: pictures of whole made-up scenes taught to primitives with the known split; anything newer in this line than SimpleProc.

Seen in the search, not read: 2411.17467 (procedural shapes for point clouds), CSGNet 1712.08290.

## Code of close projects against one shape per patch (27 Dec 2026)

Question: what do D4RT-like, DETR-like, voting and superquadric models do in training that ours does not.

How: the code of OpenD4RT, DINO, DEIM, YOLO26, VoteNet, FLM-Occ, SuperDec, SuperFlex and QuadricFormer: configs, decoders, losses, in part. Nothing run.

Found: README section "How the code of close projects is trained, against one answer per patch".

Not found: any that asks a patch of a video for a whole solid; any test of heard patches with a shared-shape code. PointGroup's code was not opened.

## Which backbone to read shapes from (27 Dec 2026)

Question: is a frozen Pi4 the right eyes for saying solids, or a video backbone like D4RT's.

How: references/ first (d4rt, arrow, 4rrow, phystate, pi4, video_probe3d), then web searches for probes of frozen features; TeX of 2512.19949, 2603.14482, 2412.09606, 2404.08636, 2603.06459, 2511.17309, in part.

Found: README section "Which eyes to read shape from".

Not found: a probe of Pi4; any test on unseen backs or whole solids; a controlled test of whether naming things hurts shape; measured time or memory of OpenD4RT's encoder; a 2026 model that says solids for a whole moving scene from video in one pass.

Follow-up, 27 Dec 2026: what the 4D models' eyes start from. Read in part from TeX: uniquery4r, track4world, point4d, omnix (new), and arrow, memor, aion, sm4rt, mose3, spartrack3d, four_anything, flow4rt. Found: README, "What the 4D models start from". Not found: OmniX's starting weights; a 4D leader testing video against image start on tracking.

## Keeping a pose steady over many frames (27 Dec 2026)

Question: how the leaders keep a pose or motion said for many frames from jiggling, in its form and its loss.

How: references/ first (uniquery4r, sm4rt, mose3, moca4d, gravhmr, pi3, pi4, recall4d, trackopt), then four web searches; TeX of GVHMR 2409.06662 and PVA-Net 2605.26879, in part.

Found: README section "Keeping a pose steady over many frames".

Not found: a one-pass 6D pose tracker of 2025 or 2026 with a test of a steadiness loss; a test of one pose plus change against a pose per frame alone. Seen, not opened: DuoMo 2603.03265, OnlineHMR 2603.17355, ProxyPose 2607.06555, RiGS 2605.23672.

## One connected shape as one list of numbers (27 Dec 2026)

Question: the best way to write one connected shape of any form as one list of numbers said from video in one pass, place and turn apart.

How: references/ first (the autoencoder section, humt_completion, i2cd, superfit), then web and arXiv searches of 2025 and 2026 on spherical harmonics, Fourier and wavelet shapes, short shape tokenizers, one-pass signed distance, code plus pose per query, MuJoCo's sdf, and people's shape seeing; TeX of the works in the README section.

Found: README section "One connected shape as one list of numbers".

Not found: a code of any form plus a pose per query on scenes in one pass (2025, 2026); a signed-distance code trained only on made-up shapes and tested on real ones; MuJoCo's cost of sdf against convex pieces. Not checked: WaLa's licence, dual_prim's tables.

## Patches saying one shape together, its reader and its frame (27 Dec 2026)

Question: how patches come to one answer per thing when the count is not known, and how it fails; whether a shape code's reader is frozen and the code itself graded; in which frame the shape is written, above all for things with no name.

How: references/ first (entity3r, sdfer, humt_completion, AnyCo), then about ten web and arXiv searches of 2025 and 2026 on queries and duplicates, slot count, scene shapes by query, latent against distance loss, frozen against joint decoder, viewer against object frame; TeX tables read.

Found: README section "Patches saying one shape together, its reader and its frame".

Not found: from pictures, frozen against joint reader, or code against distance loss (2025, 2026); a recent frame test split by known and unnamed things. Seen as search snippets only: 2606.15527, 2603.22758 (slots over-split).

## A proven reader to take over from plain DeepSDF (27 Dec 2026)

Question: a 2025 or 2026 reader of one short list as a signed distance, code out, light; what was learned since DeepSDF and by how much; the exact settings.

How: ziptok3d, cod_vae, sdfer and Dora notes first, then web and arXiv searches of 2025 and 2026; code of Compact-SDF, ZipTok3D, COD-VAE and DeepSDF read; TeX of opt_inr, SharpNet, ParCo-SDF, BladeSDF.

Found: README section "A proven reader to take over from plain DeepSDF"; settings in compact_sdf/summary.md.

Not found: thin parts measured on their own; a clean test of how the list is read for a signed distance; training time of Compact-SDF.

## Places of things against each other, and a loose shared place (27 Dec 2026)

Question: does marking neighbours' places against each other, and splitting a shared error from small ones, beat marking each thing alone; evidence against; how fine people see relative against absolute.

How: "Keeping a pose steady" and HO4RT, MoCA4D notes first, then web and arXiv searches on layout, contact, multi-person and hand-object losses, scene scale, stereo and motion thresholds; TeX tables of HMOR, 3D-RelNet, MonoPair, ARCTIC, MA-HMR, MessyKitchens, SceneGen; PDF of Chopin 2016.

Found: README section "Places of things against each other, and a loose shared place".

Not found: for things, a loss that splits shared from relative error, tested; a pair loss that harmed the own place; the full recipe in one pass. Read and of no use here: OmniHands, OCH3R, ScenePlacer, MuPPet (separate absolute and relative losses, weight not tested).

## Small things in models that say many shapes or boxes (28 Dec 2026)

How: references first, then web searches; TeX tables of Plain DETR, Deformable DETR, DETR3D, TinyFormer, Boxer, Map-Det3D, MonoDIS, 3D-MOOD; DetAny3D and WildDet3D by grep.

Found: README section "Small things: how the leaders get them right".

Not found: a 3D loss with depth measured against the thing's own size, tested; a 3D test of practising small things more often.

## Making a shape's list sayable from pictures (28 Dec 2026)

How: the README and summaries first, then the web on short shape codes, one-pass picture to code, number of training shapes.
Found: UniPR, LatentDreamer, CRISP (2412.01052), SDFer, ZipTok3D (2609.01740).
Not found: a fitted list against a writer's code from pictures; code against distances for the picture side; a curve over the number of shapes; a short-code writer and reader giving signed distance, trained on many real shapes. Not read: SDFit (2409.16178).

## 28 Dec 2026: closest projects, 23 to 28 Dec, and shapes never seen

Question: new papers, code and priors close to ours since the 25 Dec search; and how a network that says a shape's code from pictures carries over to shapes it has never seen, when it learns its training shapes by heart (random turns, the camera's axes, number of shapes).
How: 32 arXiv API abstract queries sorted by date: cs.CV, cs.RO, cs.GR and cs.LG for 23 Dec on (the newest entry was of 24 Dec, nothing later was out), and by topic back to late 2025 (superquadrics, one-pass primitives, simulation-ready from video, 3D point tracking and forecasting, unseen shapes, camera's axes, learning by heart, turning, short shape codes, category-free shape and pose); 5 web searches; 6 GitHub searches for repos made after 15 Dec, which gave only a superquadric sensor demo; about 50 abstracts. TeX read in part: PHYSCAST, SIFT-4D, I-Scene, PAGE, MCC, ZeroShape, Eq-WaLa, 2510.11687, and SDFNet's tables again.
Found: rows marked 28 Dec in "Closest projects"; README section "Shapes never seen, when the trained ones are learnt by heart".
Seen, not kept: Beyond Templates 2510.11687 (shape, size and pose in one pass from RGB-D, 149 kinds, no test of turns or number of shapes), SimuScene 2606.03994 (already logged), Articulat3D 2603.11606, BLARM 2608.31113 (a given mesh moved by a video), UniPose9D 2607.09985, ASM-6D 2610.15287, WorldFlow 2610.39278 (video and 3D paths forecast together), MoRe 2603.05078, Analytic Dynamics 2608.31025, STATERA 2610.00003 (hidden centre of mass from video), LucidLyra 2610.40495, FoundSurface 2611.34128, SNAP4D 2612.38768, World2Code 2612.41084, Video Editing is a Coding Problem 2612.39604, LitchiCore 2612.40699, WorldLifter 2612.00969, The Flip Test 2611.19822 (video models miss what a few millimetres change), GeoCo-SAVi 2609.06628, MSVS-VAE 2607.24436, Align-VAE 2610.14734, LATTICE 2512.03052, Who Handles Orientation 2604.11809 (matching: learning turns by turned data costs nothing upright when the data is large).
Not found: a one-pass model from video to a whole scene of shapes in an engine; a 2025 or 2026 test of random turns or of the number of shapes for saying a shape from pictures; any such test on frozen notes of a geometry model.
Not checked: anything put out after 24 Dec; OpenReview; papers citing D4RT or Pi4; the code of any of these; DynamicVGGT, C4G and SDFit 2409.16178, still not read. Nothing was run or downloaded but TeX.

## Shapes left empty by the form grade (28 Dec 2026)

How: references first, then TeX or code of ZeroShape, 3D-DLP, IDR, ObjectSDF++, DiMeR, MeshLRM, InstantMesh, V-Net, UniPR's supplement; 5 web searches.
Found: README section "Shapes left empty, and how one-pass methods grade form".
Not found: the same fault named for an absolute distance error through a frozen reader. Humt 2511.11074 gives no loss text. Only snippets seen: FDR-Occ 2607.03822, 2405.16099 (both weighted cross-entropy and dice). Not read: NeuS and VolSDF mask terms.

## Shapes as corners and faces, or curved patches (28 Dec 2026)

How: references first, 7 web searches, about 32 arXiv queries, about 20 abstracts; TeX read of DreamCAD, BVHMesh, UniBRep, TriSplat, and MeRM in part.
Found: README section "Shapes as corners and faces, or curved patches".
Not found: a 2025 or 2026 model from one picture to joined corners and faces, or curved patches, in one pass with no denoiser and no points or depth in.
Seen as snippets only: FTSplat 2603.05932, FLAT 2606.24876 (abstract), BrepGPT 2511.22171, CMT 2504.20830, CADDreamer 2502.20732, NURBGen 2511.06194, BRepFacetGen 2612.03899, BrepGaussian 2602.21105, View2CAD 2504.04000, Point2Primitive 2505.02043, MIRAGE-CAD 2608.28669, CADRoom3D 2612.06233, FACE 2603.01515, Q-MAGIC 2610.19777, OptimusMesh 2610.01148, Mesh BDF 2606.31777, MeshWeaver 2606.04688, Strips as Tokens 2604.09132, HiFi-Mesh 2601.21314, MeshRipple 2512.07514, FlashMesh 2511.15618, FastMesh 2508.19188, TSSR 2510.21264, CLR-Wire 2504.19174, MV2Cyl 2406.10853, 2607.05568.
Not read: the older one-pass ones (AtlasNet, BSP-Net, CvxNet), MeshAnything and Meshtron themselves (both take points in).

## Straight to the shapes of a whole scene, no depth in between (28 Dec 2026)

Question: has anyone gone from a picture or video straight to the shapes of a whole scene, with no depth map or points in between? Asked by the user after Atlas and NeuralRecon were named from memory; neither was in references/ until today, since earlier searches looked for objects, tracking and recent years only.
How: references first; three search agents in parallel (what cites Atlas and NeuralRecon, 212 papers since 2025 by title; driving and room occupancy; one picture to separate things; video to moving shapes; simple parts; scene to physics engine). Source read of Atlas, NeuralRecon, SimpleRecon, FineRecon, Fus3D, IVGT, C4RT, DistScene; the other rows as marked.
Found: README section "From pictures straight to the shapes of a whole scene, no depth in between".
Not found: one that does all of ours. DistScene and FLM-Occ do the still, one-picture part.
Not checked: arXiv's search refused us part of the time, so completing hidden parts, real to sim in one pass and signed distance questions were searched thinly; ScanNet's leaderboard; what cites DistScene, I-Scene and AGT; most code links. Not opened: LatentSurflo beyond the abstract, TrackOcc 2503.08471, OccTrack360 2603.08521, 2606.30754, SparseWorld-TC 2511.22039 (occupancy over time), VGGT-Occ 2605.16911, GenRecon 2605.23888, JRM 2603.25985, SPOON 2609.39590, SceneReGen 2608.23930, phi-Scene 2606.21596, InSpace 2607.03990, WorldBind 2612.11686, Edit4D 2610.21668, PhysCoder 2612.16566, survey 2612.21639.

## Borrowing the taught lifting part of a picture-to-shape model (29 Dec 2026)

Question: asked by the user, is there an encoder or a part of an image-to-3D model worth borrowing.
How: references first; 11 arXiv API queries (2025 and 2026), 7 web searches, 4 GitHub searches; TeX of ZeroShape-W, TripoSR, Real3D and SDFer again; TripoSR's config and code, the pages of Real3D, Fus3D, ZeroShape and ZeroShape-W. No weights or packages.
Found: README section of the same name.
Not found: a one-pass part of 2025 or 2026 with weights that beats SDFer on one picture; any test of such a part fed with another network's notes; SDFer's code or weights; ZeroShape-W's code or weights.
Seen by abstract, not fitting: Surflo 2606.13644 (VGGT notes to a short list, but points by a denoiser), Point-MF 2604.24586 (one-step points, ShapeNet kinds), Code Any Shape 2612.11712 (a language model writes the shape as a program), EscherNet++ 2507.07410 (makes new views by a denoiser), LSRM 2604.05182 (12 to 18 views, snippet).
Not checked: OpenLRM's weights licence, MeshLRM, NU-MCC; the size of Fus3D's lifting part alone.

## Why a network with one list per shape falls to the average on new shapes (29 Dec 2026)

Question: is it known that one code per shape recognises and does not rebuild, what makes the seen side followed on new shapes, and how many taught shapes it takes.
How: references first; web searches; TeX tables of 15 papers.
Found: README section of the same name; HPN 2104.00476 is the closest test.
Not found: a one-pass, depth-free network of 2025 or 2026 that reports the seen side apart on new shapes, or a curve against the number of taught shapes.
Seen by snippet only: CUPID 2510.20776 (local picture notes put into voxels, a denoiser).
Not checked: PIFu, pixelNeRF and their followers beyond what these papers say; how many shapes HPN's 1% is.

## A shape as a few flat or curved surfaces that meet at sharp edges (29 Dec 2026)

Question: asked by the user, is another way to write a shape better than a blended signed distance: simple surfaces, flat or curved, meeting at sharp edges.
How: references first (README section "Shapes as corners and faces, or curved patches" answers most of it); 6 web searches; CAPRI-Net's abstract opened, the rest from search results only.
Found: the old family that writes a solid as surfaces cutting each other: CvxNet 1909.05736 and BSP-Net 1911.06971 (flat, have a one-picture test), CAPRI-Net 2104.05652 and D2CSG 2301.11497 (curved ones too, from points or voxels, tuned again per shape), Patch-Grid 2308.13934 and MPU implicits (2003) (local surfaces joined sharply, a fit). DualPrim 2603.16133 (superquadrics added and taken away, fitted from many pictures).
Not found: a 2025 or 2026 network where each patch of a picture writes its own surface and the ones that cut it.
Not checked: what cites CAPRI-Net and D2CSG.

## How a learnt look and fix is taught (29 Dec 2026)

Question: starts, gradient, weights, one or many networks, what is fed, gain by round, failures against one shot.
How: references first; 2 web searches; TeX passages of 10 papers; code of RAFT, PyMAF, MegaPose, SPARC, ReSplat for the gradient cut.
Found: README section of the same name.
Not found: a 2025 or 2026 learnt loop that writes primitive or CAD numbers from one photo without depth.
Not checked: GSteeR 2612.07225, how SAM 3D Body's layers pass guesses on, CosyPose's gradient (MegaPose says its loss is the same).

## Newer than TripoSR (29 Dec 2026)

Question: the best one-pass and the best overall picture-to-shape models of 2025 and 2026, beside TripoSR.
How: references first; 4 web searches; Hugging Face's newest and most liked image-to-3d models; 5 arXiv API queries; TeX tables of ReLi3D, FILIGREE3D, Direct3D-V3, FLiTo, Grog3D; model cards.
Found: README section of the same name.
Not found: a one-pass model of 2025 or 2026 that beats TripoSR with weights under a free licence; code or weights of SDFer and FILIGREE3D.
Seen, not fitting: Grog3D 2612.16782 (whole scenes, TRELLIS.2 fed VGGT-Omega's points, noncommercial), IDOL of speridlabs (Gaussians only, no paper).
Not checked: PRISM 2606.25430, TRELLIS.2-Turbo 2610.18472, 2603.27797; ReLi3D's training code; the number of notes in FLiTo's list.

## A network that builds a scene the way a modeller does (29 Dec 2026)

Question: who learns to block a scene out with simple shapes and refine it; how it adds, splits, stops; how the loop is taught; who checks by laying the picture on the shapes and looking from another frame. Also how working artists do it.
How: references first (extends the 26 Dec modeller search); web searches and arXiv API queries for 2025 and 2026; TeX of 17 papers, the main text of the ones with a summary; artists' guides on 80.lv, Tuts+, Blender Artists, Polycount.
Found: README section of the same name.
Not found: the whole loop learnt for a scene; a one-pass shape network taught or checked by picture reprojection between frames; a transcript of the Ian Hubert video.
Abstract only: VIGA 2601.11109, IR4RL 2609.34587, RLRF 2505.20793, MetaSpatial 2503.18470, F4Splat 2603.21304, EcoSplat 2512.18692, AstraLOD3 2609.28061, CADre 2612.41858, Selfi 2512.08930, VGGRPO 2603.26599, VLRC 2607.02707, LGTM 2603.25745, Lucida 2608.30821, CRISP 2512.14696, NeuralPlane.
Read but without a summary: ArcPro 2503.02745 and 2501.17044 (points to building programs), Reliev3R 2604.00548, FTSplat 2603.05932.
Not checked: weights of BlenderFORGE and CodingDINO, code of Prim-Agent, appendix of 2611.03143.

## 2026-12-29: how a modeller makes a mug and a leaf, and which moves carry most of the work

How: web searches and page reads of Blender tutorials, search results on CAD step datasets.
Read: mug (desarrollolibre.net/blog/blender/creating-a-mug-in-blender-tutorial): add a cylinder, inset the top, delete the inner top and give it thickness, pull the handle out of two bevelled patches. Leaf (runningsam.github.io/blender-beginner, chapter 26 b): a plane stretched long, a few loop cuts, each cut given its own width, bent, thickened.
From search snippets only, papers not opened: CADOps-Net 2208.10555 (extrude side 35%, cut-extrude side 34% of the labelled faces), CADEvolve 2602.16317 (extrude in 83%, fillet 28%, revolve 5% of its programs).
Verdict: four moves cover it: place a simple shape and stretch, turn, taper or bend it; cut one simple shape out of it; give the outline its own width at about 5 stations, then thin and bend; join shapes. The first three are a fixed list of numbers, so a network can say them in one go. Checked by hand against our own mug, leaf and table with no network: mug .998 (cylinder and bent handle, both cut by one inner cylinder), leaf .90 with 5 widths (.78 as a flat box), table 1.000 from five boxes.

## 2026-12-29: how agents that act in a 3D world, choose views, or play games are built and taught

How: web searches on 3D editing agents, next best view, game agents shown then played, learnt stopping, graders that get pleased; TeX of 17 papers read by three reading agents and one by me.
Read: the works in README "How a player that acts in a 3D world is built and taught"; also SceneReVis 2602.09432, ToolCAD 2604.07960, SIMA 2 2512.04797, behaviour cloning at scale 2601.04575 (part of the appendix not read).
Not found: one list of flying and editing for a whole scene from video with a small network; a test of one move against many per turn; a grader fed to the player as an input, tested with and without; a price on turns tested alone.
Abstract or snippet only: Think3D-RL 2601.13029, NitroGen 2601.02427, Stop-RAG 2510.14337, 2606.27009 (choosing the best round beats a stop rule), 2610.36346, EditRefiner 2605.07457, AgentStop 2605.15206, VRR-Stop 2607.17641, 2601.05016, 2605.19748, RLCAD 2503.18549, Active3D 2511.20050, 2607.09492, OmniVerifier-M1 2605.28805, SPIRAL 1804.01118.
Not checked: whether any of the code links hold weights.

## 2026-12-29: placing helps in 3D software, and given to models that build scenes

How: references first; web searches on relations against coordinates, agents with snap, support or settling, support in sim-ready scenes, snapping in Unreal, Blender, Unity and CAD, blockout workflow; TeX of 13 papers, read in part.
Read: README section "Placing helps". Epic's actor snapping page; Blender's manual answered 403, so Blender, Unity and CAD are from search extracts.
Not found: a test with a wrong relation or floor on purpose; a count of which snaps modellers use; snap on and off in a taught small network.

## 2026-12-30: how a refiner is shown the difference between its build and the pictures

How: grep over references first (aha3d, resplat, waft, cowtracker, coop, genflow already had the tests), then 9 web searches: overlay against side by side, refiner inputs, photo cast on geometry and seen from elsewhere, warp error as input, language models spotting small shifts.
Read: README section "Showing the player what is off". WAFT and AHa-3D ablations from TeX.
Not found: photo cast on the build and seen from another spot, tested as a help; a split by place, turn and depth; one test of all three ways.
Search extracts only: DiffSpot 2605.29615, VLM-SubtleBench 2603.07888, SA4Depth 2605.28477, Virtual Rephotography 1601.06950.

## 30 Dec 2026: how a question reads several photos

How: references first, 3 web searches, PDFs of Sparse4D and PETRv2, pages of PARQ, VGGT-Det, RayDN, NCGR through a page reader. Found: README last section. Not checked: Sparse4D v2 and v3 tables, CAPE, 3DPPE, FvOR and Divide et Impera (pose noise, snippets only).

## 30 Dec 2026: how one question is kept through a video

How: references first (4rrow, videomt, 4danything, mesh4d, com4d, sam3d_video, moca4d, sparse4dv3), web pages for GenVIS, VITA, NOVIS, StreamPETR, a few searches on zero-start time layers and symmetry losses. Found and not found: README last section. Search extracts only: TVTSv2, I2V-Adapter, CosyPose, GDR-Net, PS6D 2405.11257, 4D Primitive-Mache 2512.16564. Abstract only: SARR 2604.18208.

## 30 Dec 2026: how a network is taught to build a real thing from a few shapes

How: references first (superdec, superflex, superstream, superdyn, fine_to_coarse_cuboid, prompt_primitives), 3 web searches, 5 arXiv queries, TeX of DeFormer and Robust Shape Fitting, PDF of Superquadrics Revisited. Found and not found: README last section. No 2025 or 2026 network from one photo of one real thing straight to primitives found. Not networks: SemEllipsoid 2610.42145, Compact CSG 2612.10607 (each fits one shape). Title only: DualPrim 2603.16133, SpaceControl 2512.05343. Snippet only: DPA-Net 2404.00875.

31 Dec 2026. How to cut a real scan into natural pieces, to make the answers for add and split.
How: references first (superdec, superflex, superfit, prompt_primitives), 3 web searches, abstracts and search extracts only, no TeX.
Found: people cut where the surface folds inward (minima rule, Hoffman and Richards 1984; Hoffman and Singh 1997). Learned part cutters for any mesh: PartField 2504.11451 (cuts at any number of parts, taught partly from 2D masks), P3-SAM 2509.06784 (3.7 million models with parts), PartSAM 2509.21965 (says PartField misses the insides). Parts first, then one shape a part: 2607.05568, no training, 5 to 9 shapes a thing, best Chamfer of those it measured on HumanPrim and Toys4K.
Not checked: whether their code and weights are out, licences, how they do on our scans.

31 Dec 2026. Which eyes tell how well a plain drawing of a build lies on a photo.
How: references first (foundationpose, coop, gotrack, wapr), 5 web searches (3 thorough), abstracts of four, method and introduction of PIXIE from its TeX in part.
Found: PIXIE 2607.16015 has our problem, a photo against a model with no texture: it draws depth and surface direction, not colours, and matches them to the photo with MINIMA (ren2025minima), a matcher taught on photos beside such drawings; no training of its own; best on things without texture, by its abstract. RoMa v2 2511.15706 (ECCV 2026): DINOv3 for the rough place, own fine layers; slightly behind RoMa on infrared to colour. RoMa-Omega 2609.09507: RoMa v2 on VGGT-Omega's eyes instead of DINO's beats it, 8.1 mAA by its abstract, so eyes taught on 3D from many photos carry matching once a head is taught on them, though they match poorly as they are. MuM 2511.17309 says the same against DINOv3 and CroCo v2. WAPR 2610.09535 leads the pose benchmarks, but needs measured depth and a true mesh. Judges of 3D builds in 2026 are mostly language models looking at pictures (2612.15179, 2606.18451, the latter finds such cheap scores weak).
Not found: a learnt judge of a rough build from simple shapes against a photo. No code found for RoMa-Omega.
Not checked: MINIMA on our drawings, MatchAnything beside it.
