# WAPR (Wide-Angle Pose Refinement)

arXiv 2610.09535, ECCV 2026, Southeast University. Code github.com/WangYuLin-SEU/WAPR (LGPL-2.1), weights on Hugging Face SEU-WYL/WAPR (CC-BY-ND-4.0, four files). No training code seen. Read 12 Dec 2026: the TeX (method, experiments) and the code (tracking.py, estimator.py, nets.py, recipe.py). The paper covers only estimation per image; tracking is in the code and the README only.

## What it is

A render-and-compare refiner like FoundationPose's, trained to fix a pose that is up to 90 degrees off instead of about 20. It needs RGB-D, the camera intrinsics and a metric mesh of the object.

## Tracking, step by step (wapr/tracking.py, track_many_categories_many_instances)

1. Input per object: its mesh and last pose. Optionally a centre pose: the same rotation, with translation from a propagated 2D region and the depth.
2. The WAPR net (mask channel off) refines two starts, the last pose and the centre pose, for 3 updates each.
3. The SAPR net, the same network trained for small corrections, refines the centre pose and both WAPR outputs for 2 updates each.
4. That gives 6 candidates: the last pose, the centre pose, 2 WAPR outputs and 3 SAPR outputs. The WBPS scorer picks one.
5. No re-detection and no recovery inside the loop. An optional DINOv2 recovery example is separate.

One update: crop the frame around the object at the current pose (1.2 times its diameter, 160x160), render the mesh at that pose in the same crop, and feed both to the net. The net outputs a rotation vector and a move: R' = Rot(dr) R, t' = t + dt. Then render again.

## How it differs from FoundationPose

| | FoundationPose | WAPR |
|---|---|---|
| Training range | up to 20 deg, 2 to 5 cm | up to 90 deg |
| Hypotheses to estimate from scratch | 252 | 12 (fast) or 24 |
| Input per branch | RGB + xyz, 160x160 | RGB + xyz + mask (or without mask), 160x160 |
| Net | shared CNN, then separate transformer per output, mean pool | shared CNN, a 2-layer shared transformer, then 1 layer per output, attention pooling |
| Loss | L2 on dR and dt | L1, rotation errors weighted to favour learnable large angles (angle-balanced) |
| Data | Objaverse renders, LLM-varied textures | SA6D: 944 GSO scans grown to about 50K instances, 2M BlenderProc images, symmetric poses made unique, SAM masks for training |
| Tracking step | 1 render, 1 to 2 updates | 2 starts, 5 refined candidates, scored |
| Scorer | its own ScoreNet | in the paper, FoundationPose's ScoreNet; in the code, its own WBPS |

The network is otherwise much like FoundationPose's. The main gains come from the wide training range, the symmetry handling and the data.

## Numbers

- Refiners compared with MUSE detections and 12 hypotheses (Table tab4-1, AR on LM-O / YCB-V / mean):
  - FoundationPose: 67.4 / 80.8 / 74.1
  - WAPR: 75.5 / 89.3 / 82.4, about 1 s per image
- BOP Classic-Core, 7 sets, AR:
  - Fast setting (MUSE): WAPR 80.6, under 1 s per image
  - FoundationPose (SAM6D detections): 73.4 at 29 s
  - WAPR, unconstrained with several detectors: 84.5 at 51 s
- Tracking: only a README demo, one YCBInEOAT sequence at stride 32. WAPR reaches 100% ADD recall against 68.2% for FoundationPose. No tracking benchmark.

## Why it is fast

- Few hypotheses: it can fix 90 degrees, so 12 starts cover the sphere instead of 252.
- One batch: every object and every hypothesis is stacked into one network call per update (estimator.py _refine). Rendering is batched in OpenGL (ogl.py). It runs as TensorRT FP16 engines.
- In the fast setting, 12 candidates get 2 updates, then only the top 4 get 3 more.
- Measured on an RTX 5090: about 88 to 90 objects per second for full estimation with 12 hypotheses, excluding detection (README); the paper says up to 25 per second with its two-stage schedule. A tracking step is lighter (2 starts, 6 candidates). No tracking time is given.

## Many objects in one pass?

Batched, not joint. Many objects of many categories go through each net call together, but each object keeps its own crop, render, candidates and score. There is no scene-level reasoning and nothing between objects. Every object needs its own mesh and a start pose: from estimation with a mask or box, then the last pose.

## Code (references/wapr/repo/, gitignored)

- wapr/tracking.py: tracking loop (build_hypotheses, choose_pose, track_many_categories_many_instances).
- wapr/estimator.py: WAPREstimator. estimate_many_categories_many_instances (from scratch), _refine (the update loop), _wbps (the scorer).
- wapr/nets.py: RefineNet (WAPR and SAPR) and the WBPS net.
- wapr/recipe.py: the settings (12 starts, 3 WAPR and 2 SAPR updates, rotation caps 0.70 and 0.35 rad, 160 px crop, crop ratio 1.2).
- wapr/ogl.py: batched rendering and crops.
- examples/08_ycbineoat_one_instance.py and examples/09_taco_many_instances.py: tracking demos.
