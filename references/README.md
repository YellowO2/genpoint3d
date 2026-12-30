# References

A menu of the works we know, by topic, newest first. A paper read has its own folder here with summary.md (the details; source/ and repo/ are gitignored). searches.md is the log of every search: how it was done and what it found. Trust is the venue or lab, and whether code and weights are out. "Not read" means seen only as an abstract or a search snippet.

## Closest projects

Projects that do much of what we want to do. We take their ideas, details and priors. The model expert searches for new ones every 3 days.

Last searched: 28 Dec 2026 (searches.md, "28 Dec 2026: closest projects, 23 to 28 Dec, and shapes never seen"). Rows marked 28 Dec, 25 Dec, 22 Dec, 19 Dec, 17 Dec, 16 Dec or 13 Dec were added or rewritten then.

| project | paper | what it already does like us | what it does not do | code and weights |
| --- | --- | --- | --- | --- |
| C4RT (28 Dec) | arXiv 2612.29812, c4rt/ | a video to a full surface per frame, hidden sides included, and the move of any point on it, seen or not, between any two frames; Objaverse-Anim Chamfer 2.25, next best 3.80; answering in one go blurs the hidden side, its denoiser does not | one thing per video; points along rays, not shapes; the room version is one still picture; a 50-step denoiser; weak outdoors | no code line found |
| PHYSCAST (28 Dec) | arXiv 2612.41311, physcast/ | learned rigid-body simulator that says each body's place and turn for all future frames at once; MOVi-C 33.5 mm, 7.2 degrees over 2 s against RigidFormer 143, 17.9; saying points and fitting the body after doubles the error (10.6 to 22.4 mm, MOVi-A), going step by step makes it ten times worse | needs the true shapes, places and speeds at the start; made-up data only; 1 million simulations, no gain over RigidFormer with 1,000 | project page; code not checked |
| SIFT-4D (28 Dec, main tables read) | arXiv 2612.40950 | DA3 made into a one-pass 3D tracker (any point to any time), then taught on real videos with other models' answers, moving points picked and weighted; WorldTrack moving points APD 79.0, EPE .190, against V-DPM 77.8, .216; most of the gain on real video is from the real videos themselves (Stereo4D moving APD 37.0 to 60.7), the picking adds 2.6 | points only; no Memor or Aion in its table | project page (zhengxunzhi.github.io/sift4d) |
| Inner PieceS (28 Dec, not read) | arXiv 2612.40637 | no training: cuts moving things into small nearly rigid pieces, one rigid move per piece averaged over many frame pairs, and steadies the depth with it; wobble on moving parts down 21 to 35% for VGGT-Omega, MegaSaM and DA3; scores wobble by 3D moves along tracks | works on depth maps after the fact; no shapes | not checked |
| From Parts to Sim (28 Dec, not read) | arXiv 2612.39800, ICLR 2027 | says a thing one part at a time, fine shapes first, then which of them move as one body, the joints and the physical properties; loads in a simulator | one made-up thing at a time, not a scene from video | project page (yinoqifu00.github.io/parts-to-sim) |
| I-Scene (28 Dec) | arXiv 2512.13683, iscene/ | one picture to separate whole things; writing the scene in the camera's axes lifts scenes unlike the trained ones from F 63.2 to 68.9, random piles of varied things to 72.4 | masks given; still picture; no motion | project page; code not checked |
| PAGE (28 Dec, tables read in part) | arXiv 2612.28724 | ties each image patch to a 3D place in the shape maker's own axes, so VGGT's notes are read where they belong; training VGGT along with it lowers the error per thing by 24% (.0990 to .0757) and also betters VGGT's own points on rooms | one picture; a generator; no motion | not checked |
| GenSfM (28 Dec, not read) | arXiv 2610.35522, NeurIPS 2026 | a few views, no cameras given: the shape's code and each view's pose are worked out together; poses within 5 degrees for 96%, middle Chamfer 2.8 to 3.8 times lower than a strong shape maker | one still thing; a generator | project page (dotb1ue.github.io/GenSfm) |
| AgentSTAR (28 Dec, not read) | arXiv 2609.24487 | an agent builds the shape and its joints from a video, then fits its pose by drawing and comparing; says it beats all rigid trackers it ran on HOT3D | a search per video, not a learned model | not checked |
| Velox (28 Dec, not read) | arXiv 2605.04527, CVPR 2026 | one set of shape numbers for a moving thing over time, used for 3D tracking too | starts from coloured 3D points over time, not video; one thing | project page (apple.github.io/ml-velox) |
| HO4RT (25 Dec) | arXiv 2612.32264, ho4rt/ | frozen DA3, 3D point queries told which entity they are on, then corrected by looking at the target frame and by up to four local rigid moves of neighbours on the same entity; hidden points on rigid objects 44.2 to 39.1 mm; on ADT the neighbours' motion adds nothing for hidden points | hands and held objects, masks given; points only, no shapes or physics | project page only |
| CoWTracker2 (25 Dec) | arXiv 2612.37752, cowtracker2/ | tracks on VGGT-Omega's notes plus one linear layer that says if a point moves in the world, taught on Kubric; TAPVid-3D minival 48 frames, ADT APD 45.8 (Pi4 alone 44.5), 83.3 with true depth, so depth is the limit | 2D tracker lifted with another model's depth; no objects | inference and weights out, FAIR noncommercial; about 20 GB for 100 frames |
| ReSegMap (25 Dec) | arXiv 2612.34265, resegmap/ | joins torn pieces of an object by votes over frames, for and against, and cuts wrong joins; SceneNN AP 16.7 to 19.4, but 12.7 when it only joins | RGB-D and cameras given, no training; objects do not move while seen | not found |
| PURE (25 Dec) | arXiv 2610.14698, pure/ | fine-tunes VGGT, Pi3 or DA3 on moving scenes without true depth: MoGe teaches order and local shape only, because its scale per object changes between frames; Pi3 Sintel AbsRel 0.230 to 0.212, KITTI and DyCheck unchanged | nothing scored on moving objects alone; no objects or motion | not found |
| Memor (25 Dec, tracking and method read) | arXiv 2612.38632 | one 6B geometry memory, frozen, read by small decoders; its 4D tracking decoder leads WorldTrack, moving points APD 84.3 against SM4RT 77.1, also online (83.2) | points only; 54.5K GB300 GPU-hours, internal data | promised |
| DVPSFormer (25 Dec, method and ablations read) | arXiv 2607.26165 | one set of object queries gives masks, and every pixel reads its depth from those queries; against depth per segment, pixels within 10% go 78.2 to 79.5, PQ 68.0 to 69.7 (Cityscapes-DVPS) | one frame at a time, driving; no motion or shape | page says code and models (royyang0714.github.io/DVPSFormer) |
| AnyCo (25 Dec, main tables read) | arXiv 2612.34247 | TRELLIS.2 completes a shape in the place and turn it was seen in, no canonical pose needed; from VGGT-Omega points on Toys4K, CD 4.6 against ShapeR 8.4 and SAM 3D 14.3, hidden recall 85 against 62 and 59 | one object; the points were scaled to the truth first | project page only |
| SlotCommit (25 Dec, not read) | arXiv 2612.35706 | a slot is held to its last frame only once it has taken an object; new objects taken by idle slots 27.5% to 50.9% (MOVi-C) | 2D, unsupervised | repo UARK-AICV/slotcommit, contents not checked |
| LIST3R (25 Dec, not read) | arXiv 2607.00375 | long video cut into pieces, joined again by matching the objects seen in each | reconstruction only; no object motion | page says code (yixn965.github.io/LIST3R) |
| Video2Asset (25 Dec, not read) | arXiv 2611.09661 | online street scene as separate persistent objects, each new view joined to the object's gathered evidence; fragmentation down 15.4% on nuScenes | multi-view driving video; meshes picked from a library | not checked |
| Entity3R (22 Dec) | arXiv 2611.35909, entity3r/ | learnable queries over all frames' tokens of a feed-forward geometry model, one mask per object through the clip; a quarter of the data costs 7 VEQ, a frozen encoder 8 | no motion, whole shapes or physics | not checked |
| SegVGGT (22 Dec) | arXiv 2603.19926, ECCV 2026, segvggt/ | object queries inside VGGT; tuning the backbone 23.4 to 31.9 mAP, guiding which frames a query looks at 26.7 to 31.9 | static scenes; no motion or physics | inference code only |
| IGGT4D (22 Dec) | arXiv 2607.19228, iggt4d/ | DA3-Giant made causal, with instance embeddings clustered through a video | clustering, no object queries; no rigid motion or physics | code out |
| FAST3DIS (24 Dec) | arXiv 2603.25993, fast3dis/ | one query with a 3D anchor per object on Depth Anything 3, no clustering; beats IGGT's tags on most indoor scores, not a controlled test | static indoor scenes; no motion or physics | not checked |
| MapSplat (22 Dec) | arXiv 2612.25145, mapsplat/ | a frozen feed-forward geometry trunk (MapAnything) taught to give surfaces hidden from the inputs by the loss alone: each pixel a Gaussian, rendered to depth at 4 held-out views with true cameras, no per-point target; hidden pixels AbsRel 0.37, inliers 22.5% against its backbone 0.95, 0.9%; training the trunk too is worse (0.12 to 0.15) | static scenes; held-out views 80% covisible, so near-hidden surfaces only, not the far back of an object; no objects or motion | code out (meharkhurana03/mapsplat), licence not checked |
| Recall4D (22 Dec) | arXiv 2611.33655, recall4d/ | training-free on six feed-forward 4D trackers: the long-video error is points re-predicted while unseen, not window drift (true transforms change EPE 1.569 to 1.568); static points keep one averaged world position, each moving object 32 anchors with skinning; PointOdyssey EPE down 43%, 7.6x faster | no rigid bodies or shapes, no physics; hidden moving points gain little (9 to 15%) | project page; code not checked |
| LoopMap (22 Dec, tables read) | arXiv 2612.10865 (Meta), loopmap/ | loops a pretrained VGGT-Omega, image encodings re-injected every pass; 4 loops 67.6 AUC@5 against at most 62.1 for one pass 4x deeper at the same compute; looping only the heads gains nothing (59.5 to 59.4) | static reconstruction only; loops the hidden state, not a rendered output | code and weights out (facebookresearch) |
| ReSplat (22 Dec, tables read) | arXiv 2510.08575, resplat/ | one shared refiner fed the difference between its render and the input images: 26.77 dB one pass, 27.19 refined without the difference, 29.07 with; a deeper single step gives 28.40 at most | Gaussians of static scenes | |
| LoopT3 (22 Dec, tables read) | arXiv 2612.03196 | same idea at larger scale: 25.74 dB trained without the loop, 26.01 with two loops, at about double the time; almost all from the first loop | static scenes; no same-compute control | |
| PyMAF (22 Dec, table read) | arXiv 2103.16507 | human mesh fed back to pick image features: 84.1 mm one-shot baseline, 84.3 when the loop re-reads the same global feature, 79.6 when read where the current mesh lands (80.5 for a fixed grid) | 2021, one person | |
| Layer-to-layer feedback in detectors (22 Dec, tables read) | Mask2Former 2112.01527, Deformable DETR 2010.04159, Cascade R-CNN 1712.00726, IEF 1507.06550 | own mask steering the next layer: AP 37.8 to 43.7, same layers; own box refined: 43.8 to 45.4, same FLOPs; same head re-run on its own boxes 34.9 to 35.4, separate heads 38.9; feedback saying corrections 81.0 PCKh, saying the whole answer again 73.4, one pass 74.8 | older works | |
| SCALE4D (22 Dec, not read) | arXiv 2611.35119 (Meta) | one feed-forward model for metric 3D geometry and point trajectories from one or several videos, a shared point-query representation, optional camera input; camera-given predictions self-train the RGB-only mode on unlabelled video | points only, no objects or physics; egocentric and robot benchmarks | code out (facebookresearch/rlr_scale4d) |
| ActionMeshV2 (22 Dec, not read) | arXiv 2612.29558 | animates a given 3D asset to follow a video: the pretrained VecSet latent split into a fixed identity and 128 deformation nodes per frame, generated by a motion diffusion model, so the shape cannot drift over long clips | one deformable asset, given; no scene, no rigid bodies, no physics | project page says code (actionmeshv2.rsabathier.com) |
| TransLayers (22 Dec, not read) | arXiv 2612.01792 | video layered depth: depth and existence of each successive surface along a ray, over a moving-camera video, with a memory because a surface seen in a near layer shows up in a deeper one as the view changes | transparent scenes only (glass); video diffusion | project page |
| AMoMo (22 Dec, not read) | arXiv 2612.29449 | metric 3D motion forecast from one image and an instruction, read from a video DiT's future-token attention without generating frames; ADE 13.8 cm against 24.7, 0.35 s | one image, one manipulated path, no bodies or shapes | code and data said out (yubel426.github.io/AMoMo) |
| IGGLoop (23 Dec, object part of the TeX read) | arXiv 2611.41178 | feed-forward 4D driving scenes: instance queries keep identities across frames so each object's motion and (pixel-aligned, not one whole shape) Gaussians gather evidence from all frames; a shared-weight looped transformer refines camera and depth | multi-camera driving, Gaussians for rendering, no hidden-side shape or physics | not seen |
| EVolSplat4D (23 Dec) | arXiv 2601.15951, `Miaosheng1/EVolSplat4D`, IJCV | feed-forward street scenes: each moving vehicle is one set of Gaussians in its own frame, placed per frame by a rigid pose; centres are LiDAR or depth points gathered over the frames, the network says only size, opacity and colour | boxes and tracks come from a LiDAR detector and tracker; taught by pictures and masks; says thin static structures need learned offsets, no thin score; training code and weights out (2 Oct 2026), licence file not a standard one | https://arxiv.org/abs/2601.15951 |
| PointForward (23 Dec) | arXiv 2605.11594 | feed-forward driving: 3D queries inside a moving box go to that box's own frame, become Gaussians, and are placed back at each time | boxes given; no code found | https://arxiv.org/abs/2605.11594 |
| Contact CO. (22 Dec, not read) | arXiv 2612.31204 | FoundationPose fine-tuned with 3D contact points as an extra input channel; heavily hidden objects ADD<0.1d 34.3% against 17.5% vision-only fine-tuned and 3.5% pretrained | needs the hand pose and contacts | code promised (contact-co.github.io) |
| ExecWorld (22 Dec, not read) | arXiv 2612.31059 | an LLM agent builds a sim-ready world from manipulation videos and checks it by running the demonstrated task in the simulator; Video2World V2WScore 68.14 | an agent per video, not a learned model; robot tabletop | project page |
| PhyState (19 Dec) | arXiv 2612.28870, phystate/ | RGB to forecast 3D point tracks, velocities and collisions: a frozen or 4D-tuned encoder (DINOv3 best) squeezed to a 32-channel latent, rolled forward by flow matching, read by a D4RT-style query decoder; own Kubric (24 frames, 4 seen): moving-point APD 47.2, rigidity 58.4, against a Wan2.2-latent baseline 43.5, 45.3; tuning the latent on 4D, not RGB, is what helps (39.8 frozen to 47.2) | points only: no bodies, shape or pose; rigidity scored, not built in; 256 px, 24 frames | inference, eval and weights out (yuqunw/PhyState, HF yuqun/PhyState), Stability AI Community Licence; no training script seen |
| CamTrace (19 Dec) | arXiv 2612.22282, camtrace/ | training-free: cross-attention heads of TRELLIS, TRELLIS.2, Amodal3R, Hi3DGen and SAM 3D already link each voxel to its image patch; PnP-RANSAC on them places the generated shape in the frame; ADT, SAM 3D meshes: ADD-S@0.1 0.946, rotation 10.3 deg, against SAM 3D's own pose 0.925, 11.5 and FoundationPose 0.695, 20.1; 0.5 s on a CPU | one image, one object; ties SAM 3D's pose above 20% hidden | code out, MIT (oscarbreiner/camtrace) |
| SDForcer (19 Dec) | arXiv 2612.12775, sdforcer/ | the TRELLIS.2 O-Voxel shape VAE with corner queries and a cell-local distance field, same latent; mesh distance 4.4% lower than fine-tuned TRELLIS.2, 8.4% lower than the official one (Toys4k, 512) | a shape autoencoder only | VAE training, weights and image-to-3D out, MIT (Voxoul/SDForcer, HF) |
| COG4D (16 Dec) | arXiv 2612.22443, cog4d/ | RGB video to persistent objects, each one completed mesh (SAM 3D), one scale and a pose per frame; MASt3R matches each frame to renders of the mesh, lifted to 3D pairs, then one robust fit over the whole track with a smooth-motion term; that joint fit lifts scene F-score 0.677 to 0.894 over per-frame fits (Multi-Object, 7 clips) | a chain of frozen models (pi^3, SAM 3, SAM 3D, MASt3R), no training; no tracking score, no physics | code promised (yanglei18/COG4D empty on 16 Dec) |
| RoboWorld4D (16 Dec) | arXiv 2612.23210, roboworld4d/ | forecasts metric 3D point paths; learned rigid embeddings give soft groups, each point fits a weighted Kabsch over its group, mixed in by a zero-initialised gate; without it rigidity error within a body doubles (5.6 to 10.0 mm), per-point error unchanged | robot scenes, fixed camera, 4 frames in; no shape, no object list | project page only |
| MoCA4D (13 Dec) | arXiv 2611.34370, moca4d/ | one query per object outputs a rotation and a move per frame, shared camera queries; each object query is given its box and previous 3D centre and reads RoI tokens from its own region, so it follows its object; MOVi-F causal EPE 0.219, IoU 0.717, beats SM4RT 0.233 / 0.688 | needs a 2D box per object per frame; boxes, not point tracks; frozen DA3 | not found |
| PhyVGGT (22 Dec) | arXiv 2611.22244, phyvggt/ | part queries on frozen VGGT (4 layers plus DINOv2) give part masks through a video; motion by a rigid fit on matched points, 60.4% within 10 degrees against 2.0% for a regression head on the same features (Arti4D) | articulated objects only; joint axes, not a free 6-DoF move; no whole shapes | project page phyvggt.github.io, no repo seen |
| 4RROW (13 Dec) | arXiv 2612.01686, 4rrow/ | 64 instance queries inside a DINOv3 video backbone (last 4 layers), Hungarian matched to true instances, each point picks a query by dot product; 4D, tracking and instance masks in one model; TAPVid-3D AJ 22.5 against D4RT 21.2 | queries carry identity, no pose; point motion is per point; no physics, no completion | not found |
| iSEE (13 Dec) | arXiv 2610.01201, isee/ | slots with an appearance and a position stream; a slot's attention is biased to patches near its position, and a walker carries it while hidden; reappearing object back in its own slot 86% against SlotContrast 32% (LA-CATER) | 2D, self-supervised, no depth or pose | code and checkpoints out, MIT (insait-institute/iSEE) |
| TrackOpt (13 Dec) | arXiv 2612.04828, trackopt/ | after any tracker, groups tracks by SAM3 masks and fits one rigid motion per object; TAPIP3D with its depth and cameras: minival ADT AJ 33.5, APD 44.5; ADT moving points APD 17.7 against static 46.5, rigid fit adds 0.4 on moving | per-scene fit after the fact; masks from SAM3 | code on acceptance (cvlab-kaist/TrackOpt is the page only) |
| PhysCoder (13 Dec) | arXiv 2612.16566 | monocular video to a rigid-body simulation; a coding agent writes the fitting from depth, cameras, masks and meshes, checked against renders per object and frame; 100 synthetic rigid clips (CLEVRER, Physion++, PhysInOne), position error 42% lower than its hand pipeline | an agent's search per video, not a learned model | code and example data out, MIT (davidfox-66/PhysCoder) |
| SM4RT | arXiv 2607.22534, sm4rt/ | N learned motion tokens, each a rigid twist per frame over the clip, plus sparse per-pixel weights over them; Kubric-first training; TAPVid-3D minival ADT AJ 32.5, APD 40.6 | RGB only (own depth and camera); weights on the source frame only, so no late objects; no objectness, no object labels | train.py and weights out, CC BY-NC 4.0 (wzzheng/SM4RT); 1.38B, 2.9 s per clip |
| MoSE3 | arXiv 2610.03716, mose3/ | per-pixel SE(3) over the clip from tracks plus a rigidity embedding, by a differentiable weighted Horn fit; objects by HDBSCAN after; Art-Kubric data with per-object SE(3) truth | RGB only; no object list; one query frame | inference and weights out, BSD-3; no training code; data CC BY-NC 4.0 |
| 4DAnything | arXiv 2612.02443, four_anything/ | video to one complete shape in the object's own frame plus a pose per frame; the shape prior (SAM 3D) sits inside the video model, attending across frames | one object at a time, mask given; no physics, no forecast; no tracking score | inference code MIT; weights out (SAM Licence, needs gated SAM 3D Objects); 24 GB for 32 frames; no training code seen |
| Aion | arXiv 2612.15409 (9 Dec 2026), aion/ | reconstruction, 3D tracking and forecasting in one model, built by fine-tuning a pretrained 3D backbone (VGGT-Omega); TAPVid-3D full length, RGB only, median scale: ADT AJ 42.3, APD 52.8, the highest ADT number found; a forecasting test made from TAPVid-3D minival | whole clip, not frame by frame; no bodies, no hidden-side shape, no physics; hidden points not scored; 128 H100 | no code link in the paper |
| OVOW (read 13 Dec) | arXiv 2606.31388 (ECCV 2026), ovow/ | one video to a scene of whole meshes per object with 6-DoF paths, written as URDF/GLB that stays stable in a physics engine: Qwen3-VL names, SAM 3 masks every frame, FLUX.2 + Hi3DGen meshes, RoMa v2 scale, FoundationPose from an anchor frame both ways with re-registration on failure, VGGT scene | a chain of ready models, no training; no pose or tracking score (own bench Scene-IoU-OBB 0.440); motion blur named as a limit; 3.35 s per frame; motion tracked, not simulated | code yisuanwang/OVOW runnable, own code MIT but parts non-commercial; about 40 GB VRAM |
| WildTrack3D (13 Dec) | arXiv 2612.12963, wildtrack3d/ | promptable online 3D box per object per frame: SAM 3.1 masks, metric depth, a 3D head with 8-frame memory, start from median depth in the mask plus a correction (ablation 30.3 vs 24.6); 3D AUC 37.4 seen, 49.0 unseen vs depth lifting 26.6, 30.5; 255 ms a step | boxes, no shape; a prompt per object; its Kubric set caps speeds | released 15 Dec (weikaih04/wildtrack3d): inference, training code and weights (HF weikaih/WildTrack3D, 5.1 GB), SAM Licence; data WildTrack3D-2M, including 78,400 Kubric clips with 3D box tracks and depth, CC BY 4.0 |
| VideoPhysEdit | arXiv 2609.35134 | fixed-camera video to rigid bodies in PyBullet with pose, speed, mass, friction, bounce | a search per video on mask IoU, about 8 min; spheres and boxes; still camera | not out (README and benchmark only) |
| PersistGS | arXiv 2606.03479 | a rigid-body engine carries objects through full occlusion, parameters fitted from seen frames | multi-camera; fitted per scene; Gaussians, no point tracks | not checked |
| RigidFormer | arXiv 2605.09196, rigidformer/ | a learned simulator of rigid bodies in contact on points, rigid fit as a layer, works from the seen side | starts from the true state, no video; scores object centres | official promised; unofficial MIT port lucidrains/rigidformer (pip, no weights) |
| Point4Cast | CVPR 2026 (MERL) | streaming video to 3D point maps and cameras for the past, present and future: tracking and forecasting in one model | point maps, no point identity; no bodies, no physics | promised |
| Gen-points | CVPR 2026, gen_points/ | one network does tracking and forecasting; forecasting training lifts hidden tracking | 2D pixels only | repo empty when checked |
| PRC4D | arXiv 2611.32396 | monocular multi-object 4D that carries occluded parts by physical couplings (contact, shared motion), verified over the sequence, so a held cup moves with its hand | no shape completion said; no forecast; per-scene or not unclear | none linked |
| COM4D | arXiv 2512.05272 (CVPR 2026), com4d/ | video to several complete objects in one model on a TripoSG point-set prior | a shape per frame for moving things (no point identity); still camera; no physics | code and weights out (INSAIT-Institute/COM4D) |
| MoGe-4D | arXiv 2611.32198 (Microsoft) | one feed-forward model for depth, camera and dense 3D tracking; RigIDTrack, synthetic data of rigid affine bodies with exact 3D paths | no hidden-point or completion claim; no physics | code and data "coming soon"; still not out on 13 Dec (a utils3d_moge4d package appeared 10 Dec) |
| Flow4RT (22 Dec) | arXiv 2611.40995, flow4rt/ | one dense head gives each view's point map and displaced point maps for any view pair, each with a rigidity weight; a closed-form rigidity-weighted fit gives camera, reconstruction and 3D tracks, no pose head; says best average APD on WorldTrack | per-pixel rigidity, no object list, but an object's mask on the weights gives its motion | unknown |
| Pi4 motion branch (17 Dec) | arXiv 2611.23144, pi4/ | a motion decoder on frozen Pi4 geometry gives 2D tracks lifted by the target view's point map, plus a moving-object mask (frozen SAM 2 encoder); Track4World protocol ADT 3D APD 72.90 against ARROW 77.95 | visible points only (a hidden point has no 3D position), one moving mask per pixel, no instances or rigid moves | code and weights out, CC BY-NC 4.0 |
| PhysVerse (17 Dec) | arXiv 2612.04049 | feed-forward: depth, dynamic Gaussians and dense Young's modulus, Poisson's ratio and density maps in one pass, which start an MPM simulation | soft bodies only (surgical, robot video), no rigid mass or contacts; no tracking score; abstract only | unknown |
| 4RC (17 Dec) | arXiv 2602.10094 (ICML 2026), 4rc/ | DA3 (ViT-G) trained further, end to end, so each pixel of a query frame gets a 3D position at any time: per-frame depth and camera plus a time-queried displacement field; RGB only, no masks; Kubric dense APD 85.44 (Sim(3)); TAPVid-3D ADT AJ / APD 30.2 / 38.5 in SM4RT's minival table, 18.0 / 24.7 in Aion's | points only: no objects, no rigid moves, no bodies, no physics; no hidden split reported | inference code and weights out (Luo-Yihang/4RC, HF), no training code |
| PhysTwin | arXiv 2503.17973, phystwin/ | video to a physical twin that is simulated forward and compared with the video | deformable objects; fitted per video; several cameras | code MIT (Jianghanxiao/PhysTwin) |

The projects above are not repeated below.

## 3D point tracking and forecasting

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| VGGM-Nexus | 2026-12 | VGGT-Omega encoder plus a query head that grows each query into a patch of 3D points; TAPVid-3D minival, 48 frames, ADT APD 35.4, behind TrackEverything 41.6 and CoTracker3 plus VGGT-Omega depth 40.3 in its own table | arXiv; inference and weights out (sailor-z/vggm-nexus), no training code | no; its table shows a 2D tracker on VGGT-Omega depth is a cheap strong baseline | 2612.22103, vggm_nexus/ |
| Track Action Model | 2026-12 | a video-diffusion 3D point tracker repurposed as a robot policy; forecasts dense 3D scene motion from one RGB-D frame | arXiv; abstract only | no, robot policy | 2612.22942 |
| MemWin | 2026-12 | training-free online windows for 4D models on long video; true tracks interpolated from 32 frames still score APD 0.92 or more, so benchmarks miss motion; builds HOT3D-Long | arXiv; abstract only | warning for our scoring: check our clips are not solved by interpolation | 2612.10626 |
| EDMTracker | 2026-12 | event-camera dense 3D tracker | WACV 2027; abstract only | no | 2612.03628 |
| Track4D | 2026-11 | Wan video diffusion with LoRA outputs dense 3D tracks as a video, on given point maps | NeurIPS 2026; abstract only | prior from a video model | 2611.15287 |
| JtT | 2026-10 | rigid-body motion forecast from one image by a 50M diffusion transformer on point coordinates; only diffusing per-frame velocities keeps rigidity (Kubric) | arXiv; abstract only | forecasting parameter hint | 2610.16591 |
| TrajVG | 2026-02 | feed-forward reconstruction that predicts 3D tracks with point maps and camera | arXiv; abstract only | no | 2602.04439 |
| Fast Spatial Tracking with VGGT | 2026 | fast 3D tracker on VGGT; beats TAPIP3D, within 2% of SpatialTrackerV2 | CVPR 2026; snippet only | no | - |
| WASO | 2026-12 | training-free: online 2D tracker plus MoGe-3 depth, one scale fix per frame; TAPVid-3D full split AJ 23.2, APD 33.0 | arXiv; code not checked | depth scale drift is the main error; widest table of published numbers | 2612.12897, waso/ |
| StreamTAP3D | 2026-11 | strictly causal 3D tracker, 17 FPS; WorldTrack average APD 58.2 | arXiv; code not found | streaming data point; WorldTrack only | 2611.41415, streamtap3d/ |
| SparTrack3D | 2026-12 | 3D tracker that also scores hidden points; TAPVid-3D full split, full length, VGGT-Omega: AJ 28.2, APD 38.1 (ADT 41.6, 51.9), hidden APD 23.2 | arXiv; no code | best on the full split; our hidden-point comparison | 2612.01257, spartrack3d/ |
| TrackCast | 2026-11 | forecasts full-surface 3D tracks of animals | not read | no | 2611.37954 |
| ARROW | 2026-10 | feed-forward reconstruction and tracking from any image set, on DA3-Giant; TAPVid-3D minival, no true intrinsics: AJ 24.8, APD 34.1 (ADT 36.0, 47.3) | RWTH Aachen; weights out (HF ifradlin/arrow, 1.32B, CC BY-NC 4.0, not gated), inference and eval code (ifradlin/arrow), training code "coming next" (17 Dec) | best on minival, and best in its own WorldTrack, video depth and pose tables, moving points included | 2610.01314, arrow/ |
| ReLift | 2026-10 | one corrector repairs the 3D lift of a dense 2D tracker on any geometry; WorldTrack, Sim(3): ADT APD 94.1 | arXiv; says code on its page, not opened | Sim(3) against scale-only moves a number by up to 20 APD | 2610.42136, relift/ |
| Video-Point Model (VP-WorldBench) | 2026-10 | posed cameras and text to video and 3D tracks | arXiv | forecasting rival, sim robots | 2610.28594 |
| Tracking the Unseen | 2026-09 | a Kalman filter beats learned predictors under long occlusion | not read | warning: simple laws are hard to beat | 2609.17427 |
| TrackEverything | 2026-09 | dense all-frame tracker for long video, 61M, takes outside geometry; TAPVid-3D minival, VGGT-Omega, APD 34.7 on 48 frames, 31.2 full length | arXiv; code promised | with one geometry all trackers land within 2 APD | 2609.30222, trackeverything/ |
| State-space tracker | 2026-09 | flow plus DA3 depth plus a Mamba refiner on a laptop; argues for an unscaled metric AJ | arXiv | its re-runs of others are far off; not a ranking | 2609.34035, ssm_track3d/ |
| Point4D | 2026-09 | 4D tracker, trains on 16 to 64 frames | not read | clip-length data point | 2609.09145 |
| MotionForesight | 2026-07 | video plus depth, 15 frames ahead, a LoRA on Wan 2.1 | arXiv; code not out | forecasting rival | 2607.16192 |
| MolmoMotion | 2026-06 | 3D forecasting from text and 3 frames | AI2; code out | forecasting rival | 2606.18558, molmo_motion/ |
| TrackCraft3R | 2026-05 | 3D tracker, random stride per clip | not read | stride data point | 2605.12587 |
| TAPNext++ | 2026-04 | trains on Kubric extended to 1024 frames | not read | long-clip data point | 2604.10582 |
| genpt | 2025-10 | 2D tracking and forecasting as one generative task | code out | the Gen-points idea with code | 2510.20951, genpt/ |
| What Happens Next? | 2025-09 | 2D trajectory forecasting | ICLR 2026 | idea only | 2509.21592 |
| SpatialTrackerV2 | 2025-07 | tracks and depth in one model; TAPVid-3D full split AJ 21.2, APD 31.0 (ADT 24.6, 34.7) | code and weights out | best in 2025, passed since; the baseline every paper keeps | 2507.12462, spatialtrackerv2/ |
| St4RTrack | 2025 | 4D tracking on 24-frame clips | ICCV 2025 | Kubric APD 50.65 | - |
| TAPIP3D | 2025-04 | 3D tracker on given depth and camera; TAPVid-3D full split APD 27.4 with MegaSaM, 36.1 with VGGT-Omega (ADT 32.8, 48.5) | code and weights out | our reference; our data and metric come from it; second on the full split when given VGGT-Omega | 2504.14717, tapip3d/ |
| Track-On | 2025-01 | frame-by-frame tracker with memory | code out | online matches offline | 2501.18487, track_on/ |
| CoTracker3 | 2024-10 | 2D tracker, online and offline | Meta, Oxford; code out | online close to offline | 2410.11831, cotracker3/ |
| DELTA | 2024-10 | dense 3D tracker | Snap, ICLR 2025; code out | the most compared baseline | 2410.24211, delta/ |
| SpatialTracker | 2024-04 | 3D tracker with a learned rigidity embedding | CVPR 2024; code out | closest to our grouping into bodies | 2404.04319 |
| Loci-Looped | 2023-10 | slot model that imagines dynamics while hidden: a per-object gate between guess and image that can close to 0, fed an occlusion state; ADEPT 96.6% kept tracks, 7.4% without the gate | arXiv | the predict-then-correct pattern; blackout training | 2310.10372, loci_looped/ |

## 4D reconstruction

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| Who Moved? | 2026-11 | benchmark: in 15 feed-forward 4D models the camera absorbs a dominant mover's motion | arXiv, pre-registered; abstract only | a failure to check in our estimated cameras when a big object moves | 2611.40498 |
| MoDiR | 2026-11 | token reduction for feed-forward 4D models, up to 4.3x faster | arXiv; abstract only | no | 2611.38529 |
| AGT | 2026-12 | amodal 4D for driving scenes | not read | no | 2612.12136 |
| HIST3R | 2026-11 | online against offline reconstruction | arXiv | online trails offline on camera | 2611.12011, hist3r/ |
| RICOLA | 2026-11 | self-supervised slot attention (K = 10) groups given 3D trajectories into rigid bodies; Kubric ARI 0.73 with true tracks; pose only by refit after | arXiv; code promised | how points become bodies, no pose head | 2611.37520, ricola/ |
| BAT3R | 2026-10 | long-sequence reconstruction with a classical back end | arXiv | feed-forward front, BA back | 2610.16330, ttt3r/ |
| Complet4R | 2026-03 | full geometry every frame from VGGT, scored by APD | CVPR 2026; code promised | closest scored rival on hidden parts | 2603.27300 |
| TTT3R | 2025-09 | test-time training for long sequences | code out | long-video data point | 2509.26645, ttt3r/ |
| VGGT-Long | 2025-07 | VGGT in chunks for long video | code out | 8 GB option | 2507.16443, ttt3r/ |
| SIRE | 2025-03 | 2D tracks lifted to a per-track SE(3) path with rigidity weights; trained on CO3D | arXiv; no repo found | per track, no objects | 2503.07739, sire/ |
| D4RT | 2026 | query-decoder 4D model, over 1B parameters, private data; TAPVid-3D first 48 frames AJ 21.2, APD 28.3 (ADT 24.0, 31.9), as copied in ARROW's table | DeepMind; no code or weights, but OpenD4RT (Lijiaxin0111/Open-d4rt) has both; d4rt/summary.md | numbers secondhand, 48 frames only | - |
| SM4RT, pi^4, 4RROW, V-DPM, TraceAnything, Any4D, Track4World, TrackCraft3R | 2025-26 | 4D and tracking models that report TAPVid-3D, WorldTrack or Kubric | named only | not read | - |
| Occupancy world models (SparseWorld, DIO, UNO) | 2025 | a grid per frame for driving | not read | no: heavy, no point identity | 2510.17482 |
| Shape of Motion, MoSca, OmniMotion | 2023-24 | per-video fits that move points by shared motions | not read | per video, not learned | - |

## Whole shapes: priors and completion

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| MoGe-3 | 2026-07 | point map plus a sparse 3D refiner; thin things straighter; local delta0.01 55.9 vs MoGe-2 46.6; the 3D step does it, not the losses (2D refiner, same losses, 47.0); Pi4 has the same refiner | TeX read; weights out, non-commercial | best seen side on poles, no objects | 2607.17967, moge3/ |
| Scenes as Objects | 2026-06 | 2 to 8 images to object token groups that render the scene; anchors placed from VGGT points | NeurIPS 2026; TeX read in parts; repo up | objects as units, but placed from depth | 2606.29513, scenes_as_objects/ |
| SurGe | 2026-05 | blames bent poles on convolutional decoders; neighbourhood attention and a point gradient loss | TeX read in parts | decoder choice for thin things | 2605.31577, surge/ |
| OCH3R | 2026-05 | one image to depth, category, object coordinates and whole objects in one pass; object heads raise depth delta1 88.2 to 95.6 | TeX read; no code found | depth beside objects, not from them | 2605.13018, och3r/ |
| NOVA3R | 2026-03 | 1 or 2 images to the complete scene as points; beats LaRI on the whole, not MoGe on the seen side | ICLR 2026; TeX read; weights and training code out | nothing beyond the view | 2603.04179, nova3r/ |
| RaySt3R | 2025-06 | RGB-D and a foreground mask to complete tabletop shapes by new-view depth | TeX read; weights non-commercial | needs depth first | 2506.05285, rayst3r/ |
| Depth Any Seen | 2026-09 | one image to a set of layered depths per ray, each with a presence, by an exact multi-Bernoulli loss; says overprediction 88% lower on LD-Real than stacking depths | snippet only; code promised | another loss for our per-layer real-or-not | 2609.32027 |
| JoVox | 2026-11 | latent-free discrete flow matching on a 64³ occupancy hierarchy, 1.54B transformer, 80 steps, 1.6-2 s A100; ShapeNet FID_V 2.06 vs OctFusion 46.2 | arXiv; TeX read; repo owner unconfirmed | generation only, not small | 2611.10690, jovox/ |
| DVD | 2026-05 | discrete diffusion on sparse voxel occupancy, about 550M; inpainting by training with block masks | arXiv; numbers not read | not small | 2605.07971, dvd/ |
| DinoComplete | 2026-05 | dense 32³ TSDF completion, one deterministic pass, Voxel Mamba plus a TSDF-only student of DINOv3 features; 25.97M, 28.7 ms; unseen-category CD/IoU 3.64/71.1 vs DiffComplete 4.10/67.5 at 3115 ms | NeurIPS 2026 template; TeX read; no code or weights | small fast regression, ShapeNet only | 2605.26949, dinocomplete/ |
| FlowSSC | 2026 | monocular semantic scene completion by shortcut flow matching: 1 step IoU 56.98 at 66 ms vs 16 steps 55.54 at 1044 ms (ablation_steps) | arXiv; TeX read | shortcut training makes 1 step enough | flowssc/ |
| Zakeri et al. (ua3dscancomp) | 2026 | 128³ SDF plus a per-cell uncertainty grid in, deterministic patch-latent transformer, all of Objaverse with rasterised depth, 1-20 views; 1 view IoU 0.524, without uncertainty 0.413 | WACV 2026; GPL code, HF weights | uncertainty channel worth 0.11 IoU | ua3dscancomp/ |
| MGPC | 2026-01 | partial points plus image to points, deterministic; MGPC-1M from Objaverse, GSO, ShapeNet with noisy back-projected RGB-D | MIT code, weights on Drive; TeX read | small, Objaverse-depth data recipe | 2601.03660, mgpc/ |
| Distillation-DPO | 2025 | LiDAR completion distilled with preference: 8 steps CD 0.354 vs teacher LiDiff 0.375; 1 step 0.645 | arXiv; TeX read | few-step completion | distill_dpo/ |
| ScoreLiDAR | 2024-12 | LiDiff distilled: 8 steps CD 0.342 at 5.37 s vs 0.375 at 30.55 s; 4 steps 0.326, 1 step 0.548 | arXiv; TeX read | few-step completion | scorelidar/ |
| LiDPM | 2025 | LiDAR completion with plain DDPM from the partial scan at t0: start t0 500 CD 0.437, 1000 0.600, 50 0.490 (SDEdit trade-off) | arXiv; TeX read | start-from-input numbers | lidpm/ |
| CloudDiffusion | 2025 | one-step LiDAR completion from a scaffold, 209 ms on a 4090; teacher scaffold used noised truth | arXiv; TeX read | weak, leak | clouddiffusion/ |
| Humt et al. | 2025-11 | depth view to vecset latent, latent diffusion 109-164M, cross-attention; one sample no better than regression (CD 0.1217 vs 0.1178) | 3DV 2026; MIT code, no weights | generative not better per sample | 2511.11074, humt_completion/ |
| OctFusion | 2024-08 | octree, 3-dim leaf latents, one shared U-Net, 33M, 50 steps, under 2.5 s on a 4090 | code and weights out; TeX read | small generation, no completion | 2408.14732, octfusion/ |
| LT3SD | 2024-09 | latent tree of TUDF plus feature grids for scenes; 3D-FRONT FID 13.39 vs XCube 55.35 | code out; TeX read | scenes | 2409.08215, lt3sd/ |
| SC-Diff | 2024-03 | 64³ TSDF via VQ-VAE 16³x3, DiffComplete-style control branch plus CLIP image, 100 steps, 15 s A40 | no code; TeX read | latent | 2403.12470, scdiff/ |
| XCube | 2023-12 | sparse hierarchy 16³ to 512³ with per-level VAE latents, 691M plus 80M, about 30 s | NVIDIA; code and weights; TeX read | completion only qualitative | 2312.03806, xcube/ |
| DiffComplete | 2023-06 | dense 32³ TSDF to TUDF, 3D U-Net plus ControlNet-style branch added per decoder level, 100 DDIM steps, 3-4 s; 3D-EPN l1 0.053 vs RePaint-3D 0.266 (tab:epn_bench); addition beats cross-attention (tab:fusion_opr) | NeurIPS 2023; weights not open; TeX read | the latent-free completion standard | 2306.16329, diffcomplete/ |
| LAS-Diffusion | 2023-05 | latent-free: dense 64³ occupancy, then SDF only on occupied cells at 128³; 57M, 50 steps, 10 s on a 1080 Ti | code and checkpoints out; TeX read | coarse-then-fine without a latent | 2305.04461, las_diffusion/ |
| repurpose2d, svsc | 2025-12 | points as a 2D atlas on SD 1.5 (2512.13991); per-category Diffusion-SDF for grasping (2512.16449) | weak | no | repurpose2d/, svsc/ |
| GenComplete | 2026-12 | scan completion on GenRecon (TRELLIS.2 scenes), LoRA 8: frozen SS encoder on the scan plus 4 evidence channels (occupied, unknown, free) added by zero-init projections; stage 2 scan latents plus mask; 12 steps, 8 to 10 min a room; laser F@2cm unseen 49.2 vs SG-NN 23.8 | TUM; code coming soon (GitHub ychgoaround/GenComplete, README only); TeX read | free vs unknown evidence | 2612.09978, gencomplete/ |
| Complete3D | 2026-12 | scene completion on GenRecon, LoRA 8 plus additive occupancy, free-space and reliability channels; losses only on observed parts; 12 steps, about 3 min a scene; ScanNet++ unobserved CD 0.0831 vs GenRecon 0.1070 | MIT; inference code and weights out, training code not seen; GitHub Ziruiwang409/Complete3D, HF wwwwzr409/complete3d; TeX read | free vs unknown evidence | 2612.03578, complete3d/ |
| InvisiSplat | 2026-12 | sparse-view scene completion with its own Gaussian VAE and a two-step flow, trained from scratch; about 8.5 min a scene | NeurIPS 2026; code coming soon (GitHub wkhademi/InvisiSplat); TeX read | not TRELLIS | 2612.00753, invisisplat/ |
| VPT | 2026-12 | 6D pose from a known model: for every voxel of a 3D generative latent, hidden ones included, regresses the pixel it projects to, several fields for symmetric or hidden cases; BOP seven sets AR 64.6 vs Co-op 58.4 (RGB) | arXiv; TeX read (source/) | TRELLIS 64³ latent plus DINOv2 averaged onto voxels, offline about 12 s per object, never updated; a transformer regresses each voxel's pixel, then EPnP RANSAC; YCB-V 74.4, 0.83 s; trained 7 days on 8x5090; no code; single image, not tracking | 2612.16380, vpt/summary.md |
| FORGE3D | 2026-12 | SAM 3D Objects with latent forcing: SS flow starts from the encoded partial occupancy, SLAT flow from encoded DINOv2 features on visible voxels, noise elsewhere; both flows fine-tuned; Toys4K 4 views CD 0.0080 vs Pixal3D 0.0095 | arXiv; TeX read (source/); no code found | how to start a flow from the seen latent | 2612.18731, forge3d/ |
| TENON | 2026-12 | TRELLIS.2 with a part embedding per voxel; both flows fine-tuned 40K steps with cross-attention to frozen Utonia point tokens; about 2,500 GPU-hours; 12 steps; no point-input numbers | weights promised, training code not out, licence not found (project page: code and weights coming soon); TeX read | parts idea | 2612.00147, tenon/ |
| AnchorComplete | 2026-11 | both TRELLIS.2 stages fine-tuned; seen latent from the frozen SS encoder replaces the starting noise at seen cells and the mask is concatenated every step, plus cross-attention to 768 point tokens; 40k steps a stage on 4 L40; 12 steps; local injection alone does most of the gain (Replica CD 0.086 vs 0.105 tokens only) | arXiv; code planned, no repo found; TeX read | closest to our build form | 2611.03228, anchorcomplete/ |
| Sprint3D | 2026-11 | Pixal3D (TRELLIS.2 stack) textured GLB 133 s to 4.05 s on an H200; about 85% of the old time was mesh post-processing, the flows cut from 76 to 8 evaluations by distillation; Toys4K IoU 96.78 vs base 96.97 | weights out, code out; GitHub AlayaLab/sprint3d, HF AlayaLab/sprint3d; TeX read | speed is mostly engineering, not a small net | 2611.16701, sprint3d/ |
| ArtReveal | 2026-11 | image and part masks to parts and joints, corrected when a later view shows a part moved; TRELLIS + OmniPart | weights out (rest-state models only, final checkpoint not out), training code out (rest-state only), MIT code, MIT weights; GitHub learnsyslab/artreveal, HF yunjinli/artreveal-rest-state-model | closest to refine by watching | 2611.36394 |
| PAct | 2026-02 | image and part mask to part meshes and joints, URDF; TRELLIS + OmniPart | SIGGRAPH Asia 2026; weights out, training code out, MIT code, CC BY-NC-SA 4.0 weights; GitHub Mobiuslqm/PAct, HF PAct000/PAct | the joint head to borrow | 2602.14965 |
| PhysX-Anything | 2025-11 | image to URDF and MJCF with scale and material; 7B VLM + TRELLIS | CVPR 2026; weights out, training code out (fine-tuning), S-Lab License 1.0 code, MIT weights; GitHub ziangcao0312/PhysX-Anything, HF Caoza/PhysX-Anything | minutes an object | 2511.13648 |
| Particulate | 2025-12 | a mesh to parts and a kinematic tree | Oxford VGG; weights out, training code out, code licence not found (no LICENSE file), CC BY 4.0 weights; GitHub RuiningLi/particulate, HF rayli/Particulate | could articulate our shape | 2512.11798 |
| SkinTokens / TokenRig | 2026-02 | a mesh to a skeleton tree plus per-vertex skin weights in one token sequence (Qwen3-0.6B); UniRig's successor | VAST; MIT, weights on HF VAST-AI/SkinTokens | rig our built shape: argmax skin weight cuts it into bones with parent and joint | 2602.04805 |
| Puppeteer | 2025-08 | a mesh to skeleton and skin weights, then animates the rig to follow a video by differentiable fitting | ByteDance Seed, NeurIPS 2025; Apache-2.0, weights out; Articulation-XL2.0 data (59.4K rigs) | rig plus fitting joint angles to a video | 2508.10898 |
| UniRig | 2025-04 | a mesh to skeleton (autoregressive) and skin weights (bone-point cross attention); Rig-XL 14K rigs | VAST, SIGGRAPH 2025; MIT, staged weights | rig our built shape | 2504.12451 |
| MagicArticulate, RigAnything | 2025-02 | a mesh to skeleton and skin weights, autoregressive | MagicArticulate Apache-2.0 (CVPR 2025); RigAnything Adobe research licence (TOG 2025) | older rigging | 2502.12135, 2502.09615 |
| BLIP-3D | 2026-12 | text or 1 to 4 images on TRELLIS.2 | Salesforce; weights out, training code out, CC BY-NC 4.0 code and weights; GitHub SalesforceAIResearch/BLIP-3D, HF weikaih/BLIP-3D | no partial points | 2612.04855, blip_3d/ |
| Direct3D-V3 | 2026-11 | image or coarse mesh to SDF | DreamTech; weights out, training code not out (listed as todo), MIT code and weights; GitHub DreamTechAI/Direct3D-V3, HF wushuang98/Direct3D-V3 | weak | - |
| Channel Match | 2026-10 | few-step distillation of the TRELLIS.2-4B shape flow, student from TRELLIS.2; shape 5.29 s to 1.18 s; Toys4K FD-DINOv2 4 steps 113.56 vs teacher 12 steps 106.66; fixes per-channel drift that breaks the frozen texture flow | arXiv; code not checked; TeX read | how to make TRELLIS.2 few-step | 2610.15321, channel_match/ |
| Coarse3D | 2026-10 | TRELLIS.2 structure stage with a VGGT tower | arXiv; paper withdrawn, no code | none | 2610.41231 |
| GenIA | 2026-10 | SAM 3D refined per object, 100 test-time steps | Meta; no own weights (test-time, needs gated SAM 3D Objects), training code n/a, code out, CC BY-NC 4.0; GitHub facebookresearch/GenIA | offline, weak | 2610.12388 |
| Idol | 2026-10 | one image to Gaussians | weights out (needs gated DINOv3 and FLUX.2), training code not out (inference SDK only), Apache-2.0 code and weights; GitHub speridlabs/idol-sdk, HF speridlabs/idol; no paper | no | - |
| Test-time partial observations | 2026-09 | depth rays guide SAM 3D | arXiv; weights not found, code not found | test-time trick | 2609.10531, partial_obs_sam3d/ |
| Axolotl3D | 2026-07 | Hunyuan3D 2.1 tuned on posed images, masks and partial points | NVIDIA; weights not found, training code not found, licence not found (no code link on paper or project page) | closest to our bodies' inputs | 2607.20660, axolotl3d/ |
| Scene-SAM3D | 2026-07 | posed views, masks and depth to scene shapes | arXiv; no own weights (training-free on SAM 3D), code promised (GitHub xibi777/Scene-SAM3D is empty), licence not found | maybe | 2607.16805, scene_sam3d/ |
| FlowObject | 2026-06 | training-free guidance on TRELLIS: per-step masked BCE on the decoded occupancy plus L1 to the encoded seen grid | arXiv; code not found; TeX read | slow | 2606.19019, flowobject/ |
| MM-TRELLIS | 2026-06 | frozen TRELLIS guided at test time by a masked BCE gradient on LiDAR voxels plus a rotation fit; 100 steps, 37.3 s per vehicle on an H20 | arXiv; no own weights (uses TRELLIS-image-large), training code not out, inference code out, no licence file; GitHub HongliXiao/MM-TRELLIS; TeX read | no, vehicles only, slow | 2606.24301, mm_trellis/ |
| GenRecon | 2026-05 | TRELLIS.2 retrained for scenes; base of GenComplete and Complete3D | MIT, training code out (GitHub kasothaphie/GenRecon); not read | base for scene completion | 2605.23888 |
| Lift4D | 2026-06 | SAM 3D per frame, 30 min for 32 frames | arXiv; no own weights (per-video training on gated SAM 3D), training code out, MIT code; GitHub yehonathanlitman/Lift4D | no, slow | 2606.23688 |
| World Tracing | 2026-06 | layered rays by diffusion: every pixel's ordered crossings with surfaces, whole scene with no cut-outs; a video model by added temporal attention | World Labs, NeurIPS 2026; weights out, inference only, CC BY-NC-ND 4.0; 1.7B, trained on 64 H100; the video model needs an object mask; GitHub haoz19/world-tracing | not a start for us; the form to copy | 2606.13652, layered_geometry/ |
| NVPanoptix-3D | 2025-11 | Uni-3D with a VGGT backbone: one image to objects, walls and floor as voxels; 1.4B, 40 GB to train | model card only; NVIDIA non-commercial, no comparison given | too big for us | nvidia/nvpanoptix-3d, nvpanoptix3d/ |
| LaRI | 2025-04 | one image, one pass, regression: every pixel's ordered ray crossings (seen and hidden), objects and scenes, no masks | ICML 2026; weights, training code and data out, no licence file; ViT-L from MoGe, 16K Objaverse objects, 4 A100; on GSO within a little of TRELLIS; GitHub ruili3/lari | the form for a shape head in our network | 2504.18424, lari/ |
| VolFill | 2026-05 | geometry features beat DINOv2 for filling hidden surfaces | weights out, training code not out (listed as todo), MIT code and weights; GitHub ngoductuanlhp/VolFill, HF TuanNgo/VolFill | hint on frozen features | 2605.31466, volfill/ |
| DinoComplete | 2026-05 | 26M completion network, about 20 A40 hours | arXiv; weights not found, training code not found, licence not found | cost data point | 2605.26949 |
| Pixal3D | 2026-05 | pixel-aligned image or views to shape | TencentARC, SIGGRAPH 2026; weights out, training code out, MIT code and weights; GitHub TencentARC/Pixal3D, HF TencentARC/Pixal3D-T | no partial-input result | 2605.10922, pixal3d/ |
| RecGen | 2026-04 | occluded objects from 1 or 2 RGB-D views | Toyota Research Institute; weights out, training code out, TRI non-commercial licence for code, CC BY-NC 4.0 weights; GitHub TRI-ML/recgen, HF TRI-ML/RecGen | maybe | 2604.27106, recgen/ |
| 3D-Fixer | 2026-04 | TRELLIS tuned on partial point clouds: frozen DiT plus a trainable 12-layer branch per stage fed the partial 64³ grid through TRELLIS's VAE; 25 steps, 30 s per scene on a 5090; 32 RTX 5090 to train | HorizonRobotics, CVPR 2026; weights out, training code out, Apache-2.0 code and weights; GitHub HorizonRobotics/3D-Fixer, HF HorizonRobotics/3D-Fixer | best start for our shape prior | 2604.04406, three_d_fixer/ |
| Latent into video model | 2026-04 | a 3D generator's inner code fed into a video model | CVPR 2026; weights not found, code not found | inner code beats final shape | 2604.12309 |
| Points-to-3D | 2026-03 | TRELLIS SS flow fully fine-tuned to inpaint: input concat[m·q_vis + (1-m)·noise, m]; 50 steps (25 inpaint, 25 refine); 20k steps on 4 A100; Toys4K CD 0.013 true points, 0.024 VGGT points, TRELLIS 0.034 | arXiv; weights promised, training code not out, licence not found (project page: code coming soon) | close second | 2603.18782, points_to_3d/ |
| MV-SAM3D | 2026-03 | training-free SAM 3D fusion over posed views | no own weights (uses SAM 3D Objects), training code n/a, code out, SAM License; GitHub devinli123/MV-SAM3D | runnable now | 2603.11633, mv_sam3d/ |
| LaS-Comp | 2026-02 | training-free on TRELLIS: replaces seen cells in the decoded 64³ grid, re-encodes, plus a one-step BCE gradient; 100 steps, 35.9 s, 10.3 GB on a 3090 | CVPR 2026; no own weights, code out, MIT; Direct3D-S2 version not out; GitHub DavidYan2001/LaS-Comp; TeX read | slow | 2602.18735, las_comp/ |
| ForeHOI | 2026-02 | hand-held clip to a TRELLIS mesh and poses | CVPR 2026; weights out, training code out, MIT code, weights licence not found; GitHub Tao-11-chen/ForeHOI, HF YuantaoChen/ForeHOI | one hand-held object | 2602.06226 |
| MGPC | 2026-01 | partial points and image to a whole shape, Objaverse | weights out (Google Drive), training code not out (promised after acceptance), MIT code, weights licence not found; GitHub L-J-Yuan/MGPC | fallback | 2601.03660 |
| Affostruction | 2026-01 | TRELLIS architecture trained from scratch (450k steps); fused DINOv2 voxel features condition the SS flow; 5 steps, about 0.25 s vs TRELLIS 1.29 s at 25 | CVPR 2026; MIT, training code and weights out; GitHub chrockey/Affostruction, HF chrockey/Affostruction; TeX read | output is affordance, not shape latent | 2601.09211, affostruction/ |
| ShapeR | 2026-01 | posed frames, sparse points, masks to a metric shape | Meta, CVPR 2026; weights out, training code not out, CC BY-NC code and weights; GitHub facebookresearch/ShapeR, HF facebook/ShapeR | its inputs match ours | 2601.11514 |
| Zakeri et al. | 2026 | latent completion on all of Objaverse | WACV 2026; weights out, training code out, GPL-3.0 code, weights licence not found; GitHub cgtuebingen/ua3dscancomp, HF zakeri68/3D-scancomp-objaverse | not read | - |
| SpaceControl | 2025-12 | training-free SDEdit on TRELLIS from encoded voxels at a chosen t0; misses unseen backs at low coverage | ICLR 2026; no own weights, code out, MIT; GitHub spacecontrol3d/spacecontrol; TeX read | no, used true depth | 2512.05343, spacecontrol/ |
| SAM 3D Objects | 2025-11 | image and mask to full shape and pose; 1.2B geometry flow plus 0.6B refine flow; 3.14M shapes from a model-in-the-loop data engine, Elo near-linear in data; shortcut fine-tune: 1 step 38x, 4 steps 10x faster than 25 with CFG; SA-3DAO chamfer 0.0400 vs TripoSG 0.0844, TRELLIS 0.0902 (table_comparison_metrics) | Meta; weights gated, training code not out, SAM License; GitHub facebookresearch/sam-3d-objects, HF facebook/sam-3d-objects; TeX read (method, distillation appendix) | best quality; 1-step mode worth timing | 2511.16624, sam3d_objects/ |
| MDT-dist | 2025-09 | distils both TRELLIS flows from 25 steps to 1 or 2; 0.68 s at 1 step a flow on an A800, 9x faster | AAAI 2026; Apache-2.0, training code and checkpoints out; GitHub Zanue/MDT-dist, HF Zanwei/mdt-dist | few-step TRELLIS | 2509.04406, mdt_dist/ |
| Humt et al. | 2025-11 | depth image to a latent set, real Kinect test | 3DV 2026; weights not found, training code out, MIT code; GitHub DLR-RM/shape-completion | cost data point | 2511.11074 |
| ShapeGen | 2025-11 | shape generation | SIGGRAPH Asia 2025; weights not found, code not found | cost data point | 2511.20624 |
| TripoSG | 2025-02 | 1.5B flow plus a VAE that takes points; 2M objects; Normal-FID 9.47 / 8.38 / 8.12 at 512 / 2048 / 4096 tokens, full data and size 3.36: more data gains more than more resolution (diffusion_scaling ablation) | VAST; weights out, training code not out, MIT code and weights; HF VAST-AI/TripoSG; TeX read | cheapest points-in layer, fits 8 GB; FlashVDM applies | 2502.06608, triposg/ |
| Hunyuan3D 2.1, Omni | 2025 | image (Omni also points) to mesh | Tencent; weights out for both, training code out for 2.1 and not out for Omni, Tencent Hunyuan Community License for both; HF tencent/Hunyuan3D-2.1, tencent/Hunyuan3D-Omni | trainable; licence risk; Omni joins partial-point tokens to the image tokens, no numbers | Tencent-Hunyuan/Hunyuan3D-2.1, 2509.21245, hunyuan3d_omni/summary.md |
| TRELLIS, TRELLIS.2 | 2024-25 | sparse voxel latent shape generators; TRELLIS B/L/XL on about 500K objects: Toys4K FD_dinov2 265.3 / 238.6 / 237.5, so L to XL adds little on unseen shapes (Table ablation_scale) | Microsoft; weights out, training code out, MIT code and weights (TRELLIS.2 checked: microsoft/TRELLIS.2, HF microsoft/TRELLIS.2-4B); TRELLIS TeX read | base of 3D-Fixer; 16 to 24 GB | microsoft/TRELLIS, trellis1/ |
| Step1X-3D | 2025 | 1.3B geometry from one image | StepFun; weights out, training code out, Apache-2.0 code and weights; GitHub stepfun-ai/Step1X-3D, HF stepfun-ai/Step1X-3D | image only | - |
| Retrieval completion (Benefit from Reference) | 2025-07 | point completion with retrieved library shapes fused by cross-attention; plain retrieval CD 1.443 to 1.361, the rest of the gain (to 0.988) from alignment and gating | arXiv 2507.14485; TeX read | retrieval adds modestly on top of a trained net | retr_pc/ |
| PartRAG | 2026-02 | retrieval-augmented part generation from a 1,236-object library; retrieval alone CD 0.1726 to 0.1598, full 0.1528 (ablation_components) | arXiv 2602.17033; TeX read | modest | partrag/ |
| Memorization in 3D shape generation | 2025-12 | 80M / 323M / 1.5B shape generators on 50K objects; more data less memorisation, bigger models more; "the small model fails to generate high-quality shapes" on train and test | arXiv 2512.23628; TeX read; plots only | small models underfit both, like ours | memor3d/ |
| FlashVDM | 2025-03 | Hunyuan3D-2 (1.1B; 2mini 0.6B, about 6 GB) 34.85 s to 1.04 s: 45x faster vecset decoding plus 5-step progressive flow distillation; Uni3D-I 0.3095 vs 0.3151 (cmp_dit); same table SF3D 0.2676, SPAR3D 0.2679, TRELLIS 0.3116 at 7.3 s | Tencent; weights out, Tencent Community License; TeX read | about 1 s at diffusion quality; also for TripoSG, Step1X-3D | 2503.16302, flashvdm/ |
| SPAR3D | 2025-01 | small point diffusion guesses the hidden side, then regression meshes it; 2.0B, 0.7 s, about 10.5 GB; GSO CD 0.120, FS@0.1 0.584 vs SF3D 0.137, TripoSR 0.145 in its table | Stability community licence, gated; TeX read | best hidden side of the sub-second regressors | 2501.04689, spar3d/summary.md |
| SF3D | 2024-08 | feed-forward regression to a UV-unwrapped low-poly mesh; 1.0B, 0.5 s H100; GSO CD 0.098, FS@0.1 0.701 vs TripoSR 0.111, InstantMesh 0.138 at 32 s, LGM 0.195 (3d_comparison) | Stability community licence, gated; TeX read | sub-second, but hidden sides weaker than diffusion | 2408.00653, sf3d/ |
| G3PT | 2024-09 | autoregressive coarse-to-fine 3D tokens; test cross-entropy a power law in parameters up to 1.5B, data fixed | arXiv 2409.06322; TeX read; plot only | scaling evidence, no small-model numbers | g3pt/ |
| Direct3D-S2 | 2025 | one image to sparse SDF | NeurIPS 2025; weights out, training code not out, MIT code and weights; GitHub DreamTechAI/Direct3D-S2, HF wushuang98/Direct3D-S2 | no partial input | - |
| Amodal3R | 2025-03 | images with occlusion masks to hidden GSO objects: mask-weighted cross-attention, both TRELLIS flows fine-tuned 20K steps on 4 A100 (about 1 day); under 10 s per object | weights out, training code out, S-Lab License 1.0 code, CC BY 4.0 weights; GitHub sm0kywu/Amodal3R, HF Sm0kyWu/Amodal3R; TeX read | image masks, not points | 2503.13439, amodal3r/ |
| PartCrafter, MIDI-3D, Mira-Scene, TripoSplat, TripoSF | 2025 | other image-to-3D releases | PartCrafter: weights out, training code out, MIT (wgsxm/PartCrafter); MIDI-3D: weights out, training code not found, Apache-2.0 (VAST-AI-Research/MIDI-3D); Mira-Scene: weights out, training code out, MIT (VAST-AI-Research/Mira-Scene, HF Yang-Tian/Mira-Scene); TripoSplat: weights out, training code out (runjie-yan/TripoSplat-Training), MIT (VAST-AI-Research/TripoSplat); TripoSF: weights out, training code not out, MIT (VAST-AI-Research/TripoSF) | no partial input | - |
| Hi3DGen, Sparc3D, UniLat3D, Ultra3D, CUPID, OmniPart | 2025 | other image-to-3D | Hi3DGen: weights out, training code not out, MIT (bytedance/Hi3DGen, HF Stable-X/trellis-normal-v0-1); Sparc3D: weights not found, training code not out, no licence (lizhihao6/Sparc3D has only a README); UniLat3D: weights out, training code not found, Apache-2.0 code, MIT weights (UniLat3D/UniLat3D); Ultra3D: code and weights not found (project page only); CUPID: weights out, training code not out, MIT (cupid3d/Cupid, HF hbb1/Cupid); OmniPart: weights out, training code out, MIT (HKU-MMLab/OmniPart, HF omnipart/OmniPart) | no | - |
| SymmFusion, GenPC, DeOcc-1-to-3 | 2025-26 | partial shape completion | SymmFusion: not found; GenPC: no own weights (uses InstantMesh), code out (SDS refinement not out), MIT (GenPC-Team/GenPC); DeOcc-1-to-3: weights out (Google Drive), training code out, Apache-2.0 code (Quyans/DeOcc123) | not read | - |
| Dora-VAE 1.1 | 2024-12 | shape VAE on 65k points | ByteDance Seed; Apache | fallback | Seed3D/Dora-VAE-1.1 |
| POC-SLT | 2024-11 | latent completion on ShapeNet | arXiv | weak on real objects | 2411.05419 |
| TripoSR | 2024-03 | image to triplane, feed-forward regression, under 0.5 s A100; GSO CD 0.111, FS@0.1 0.651 (SF3D table) | MIT, weights out; TeX read | tested by us: no; weak backs | 2403.02151, triposr/ |
| Michelangelo | 2023 | shape VAE | GPL-3.0 | no | - |
| 3DShape2VecSet | 2023 | latent set shapes | SIGGRAPH 2023 | cost data point | - |
| AdaPoinTr, PoinTr | 2021-23 | ShapeNet point completion | MIT | weak on unseen kinds | - |
| Sonata, PTv3 | 2024-25 | point backbones | Meta | no completion evidence | - |
| Uni3D, OpenShape, Point-MAE | 2022-23 | point encoders for meaning | weights out | no | - |
| Uni-3D | 2023-10 | one image, no masks: 100 queries give masks, depth and the kernels that cut whole objects, walls and floor out of a voxel volume; bipartite matching; 3D-Front PRQ 53.5 | ICCV 2023; Apache-2.0, weights and training code | the small published form of queries plus scene; 3 cm voxels | uni3d/ |
| BUOL | 2023-06 | same task, objects grouped by offsets to 2D centres, no matching; PRQ 54.01 | CVPR 2023; MIT code; TeX read in parts | grouping instead of pairing | 2306.00965, buol/ |
| Panoptic 3D scene reconstruction (Dahnert) | 2021-11 | names the task; 2D instances and depth lifted into a sparse voxel U-Net; PRQ 42.60 | NeurIPS 2021; TeX read in parts | the first | 2111.02444, dahnert_panoptic3d/ |

### A per-object memory built over a video and decoded into the whole shape (17 Dec 2026)

Asked: how the best work keeps a compressed code per object, updated over frames, that decodes into the whole shape, the unseen back included. Quotes checked in the TeX unless marked.

| Work | Code per object | How frames update it | Decoder | Training signal | Release | Result | Folder |
|---|---|---|---|---|---|---|---|
| SAM 3D-Video | SAM 3D's latent plus a seen/free voxel record | warm start from the previous latent, observed voxels held | frozen SAM 3D (mesh or Gaussians) | none, only a linear visibility probe | not found | DTC F@1 67.2, per-frame SAM 3D 55.7, MV-SAM3D 70.6, ReconViaGen 73.8, best single frame 76.3 | 2612.12129, sam3d_video/ |
| ShapeR | Dora VecSet latent | attention over up to 16 views at once, not recurrent | VecSet to SDF | true meshes (600K) | weights out, CC BY-NC | CD x10^2 2.375 vs 6.483 next | 2601.11514, shaper/ |
| MV-SAM3D | SAM 3D latent | per-view velocities averaged at each flow step | frozen SAM 3D | none | code out | DTC F@1 70.6 | 2603.11633, mv_sam3d/ |
| Stream3D | a cache of the most informative frames | top-D frames per token kept | frozen SAM 3D or TRELLIS.2 | none | not stated | DTC F@1 62.5 | 2605.21472, stream3d/ |
| 4DAnything | one structured latent per frame, joined by cross-frame attention | attention over all frames | 4DGS: canonical shape plus deformation | tracking, isometry, rendering, pseudo-GT | promised | Syn4D CD 0.184 vs 0.213 per frame | 2612.02443, four_anything/ |
| Mesh4D | Hunyuan3D 2.1 VecSet from frame 1 only | shape not updated; motion latent attends to the video | VecSet mesh plus deformation | true meshes | not checked | not read | 2601.05251, mesh4d/ |
| COG4D | a mesh, not a latent | completed once per track | frozen SAM 3D | none | promised | see cog4d/ | 2612.22443, cog4d/ |
| tttLRM, LaCT | fast weights for the whole scene, not per object | each view updates the weights | Gaussians | rendering only | LaCT out | renders seen views, no back-side shape score (page reader) | 2602.20160, 2505.23884 |
| OSRT, SlotLifter, uOCF, ObSuRF | a slot per object | Slot Attention over views in one pass | renders, or density per slot | rendering only | ports out | no shape of the back scored (page reader) | 2206.06922, 2408.06697, 2402.07376, 2104.01148 |
| Neural Assets | DINO appearance tokens plus a 3D box pose token | source frame gives appearance, target frame pose | Stable Diffusion 2.1, images only | MOVi-E frame pairs, denoising | code out | MOVi-E PSNR 20.05 (page reader) | 2406.09292 |

Decoders used as the shape code (page reader unless marked): 3DShape2VecSet (512 x 32 vecset, occupancy), Hunyuan3D ShapeVAE (vecset to SDF; TeX Table: V-IoU 93.6% vs 87.88% for 3DShape2VecSet), Dora (1,280 codes), TripoSG (vecset to SDF), TRELLIS and TRELLIS.2 (sparse voxels with 8 or 32 channels), Direct3D-S2 (sparse SDF).

Older optimisation route: a DeepSDF code re-fitted every k frames (2209.12009, App E.2), DSP-SLAM fits the code once then poses only (2108.09481), FroDO fuses per-image codes into one (2005.05125). Page reader only.

Not found: a learned recurrent per-object latent, trained to decode into the whole shape, on MOVi or anywhere else. Slot papers on MOVi stay 2D or render-only.

### Which shape autoencoder holds each object's code (18 Dec 2026)

Ranked by size and speed first, among those still near the top. Code size is tokens x channels.

| VAE | Code | Recon, shared table | Generator | Weights, licence | Pose |
|---|---|---|---|---|---|
| Hunyuan3D-2mini ShapeVAE | 512 x 64, fixed, unordered | none for the 512 mini; Hunyuan3D-2.1-Shape: Toys4K CD 4.37 (ShapeGen 2511.20624, VAE table), CD 0.54 x1e5 (LoG3D 2511.10040, Sec 4 table) | 0.6B, trained on 512 tokens; Turbo and Fast versions | out; Tencent Hunyuan Community | canonical |
| TripoSG VAE | 2048 x 64 | Toys4K CD 4.68 (ShapeGen) | 1.5B, 8 GB VRAM; TripoSG-scribble 512 tokens, CFG-distilled | out; MIT | canonical |
| Dora-VAE 1.1 | 256 to 1280 (2.0K/4.1K in TRELLIS.2 table) | Toys4K CD 4.52 (ShapeGen); CD 0.39 (LoG3D); decode 37.7 s (TRELLIS.2 2512.14692 Tab 1) | none of its own | out; Apache | canonical |
| TRELLIS.2 SC-VAE | 2.2K x 32 sparse at 512; 9.6K at 1024 | best in TRELLIS.2 Tab 1 (Toys4K MD 0.0323, F1 0.888), decode 0.077 s A100 | 4B total, about 3 s H100 at 512 | out; MIT | canonical |
| TRELLIS SLAT (SAM 3D) | 64^3 sparse x 8, about 20K; SAM 3D shape 16^3 x 8 = 4096 tokens | CD 0.39 (LoG3D); decode 0.108 s | 2B; SAM 3D geometry 1.2B, 1 and 4 step distilled | out; MIT; SAM 3D gated | canonical; SAM 3D keeps R, t, s as one separate token |

- Hunyuan3D 2 (2501.12202) sections/method/geometry.tex: "the specific latent token of our ShapeVAE in the sequence does not correspond to a fixed location in the 3D grid". 2mini sizes are from its Hugging Face configs (num_latents 512, embed_dim 64) and card ("a 0.6B shape generator").
- Dora (2412.17808) table_compare.tex: 256 codes lose detail on complex shapes, L4 CD x1e4 24.527 against 5.265 at 1280.
- No vecset decode time read: it queries an occupancy grid (2mini default octree_resolution 380), far slower than TRELLIS.2's 0.077 s. FlashVDM (Hunyuan's fast decoder) not read.
- Checked 18 Dec, TeX: none of these has released weights and beats Hunyuan3D-2.1, TripoSG and TRELLIS.2 in a table that compares them.
  - TripoSF (2503.21732): MIT VAE weights, sparse 256^3 x 8. LoG3D's table has CD x1e5 0.07 against Hunyuan3D-2.1 0.54, but at 1024^3 against 256^3. TRELLIS.2 Tab 1 has SparseFlex 512 at 56K tokens, MD 1.303 against TRELLIS.2 512's 0.0323.
  - Sparc3D (2505.14521): no weights. Its tab:vae_compare is against TRELLIS, Craftsman, Dora and XCube only.
  - Ultra3D (2507.17745): reuses the Sparc3D and Hunyuan3D 2 VAEs. No weights.
  - UniLat3D (2509.25079): MIT weights, 16^3 x 8. tb:ablation_vae compares rendered PSNR against TRELLIS only (Mesh 32.35 against 31.91).
  - Step1X-3D (2505.07747): Apache weights, vecset 2048 x 64. "we scale the latent set size to 2048". No VAE recon table.
  - Hunyuan3D 2.5 (2506.16504): VAE comparison commented out of the TeX, no shape weights. No Hunyuan3D 3.0 paper found.
  - LaGeM (2410.01295): MIT, compared only with VecSet on ShapeNet.
  - COD-VAE (2503.08737): 64 x 32. table:objaverse has "Ours (M=64)" IoU 79.9 CD 0.046 against VecSet M=1024 79.8 0.051. README: "Currently, we provide the weights of VAE trained on Shapenet."
  - ZipTok3D (2609.01740): 1 to 4 tokens match COD-VAE 64 in tab:reconstruction-main (TRELLIS data, 4 tok: IoU 75.31, CD 0.0166, F1 95.92; COD-VAE 64: 75.75, 0.0168, 95.98). Code only, no checkpoint.
  - None compares against Hunyuan3D-2.1, TripoSG or TRELLIS.2.

### The same job in 2D: amodal completion and one-image novel view (21 Dec 2026)

Drawn with the 3D ones in docs/image_to_3d.html.

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| GEODE | 2026-12 | pix2gestalt plus a head that denoises the whole outline as a distance field and steers the colour at every step; zero-shot COCO-A 83.9 vs pix2gestalt 81.8, KINS hidden part 37.4 vs 22.6 | arXiv, own tables; no code | best numbers; shape first, colour after | 2612.01731, geode/summary.md |
| Tuning-free amodal by inpainting | 2025-03 | no training: a public inpainting model fills the visible object's hull; KINS 60.4 vs pix2gestalt 39.2, COCO 82.7 vs 82.9, BSDS 75.6 vs 80.8 | AAAI 2026; TeX read | a big generator already holds the prior | 2503.18947, tuningfree_inpaint/summary.md |
| pix2gestalt | 2024-01 | SD image-variations UNet fine-tuned on 837K pairs made by pasting an object over a whole SA-1B one; CLIP by cross-attention, image and mask latents as extra channels; COCO-A 81.8, BSDS-A 82.4 | CVPR 2024; weights; rerun by every later paper | the 2D baseline | 2401.14398 |
| SEVA | 2025-03 | multi-view UNet from SD 2.1, 1.3B, Plücker rays as channels; one image GSO PSNR 20.65 vs SV3D 20.38, OmniObject3D 19.25 vs 19.28; needs a scale sweep for one image | ICCV 2025; gated weights, non-commercial | generative one-image NVS with weights | 2503.14489, seva/summary.md |
| LVSM | 2024-10 | plain 24-layer transformer over image and Plücker tokens, from scratch, one pass; 4 views GSO 31.71 vs GS-LRM 29.59; cannot make up unseen regions (its limitations) | ICLR 2025 oral; re-implemented code, scene weights only | regression NVS reference | 2410.17242, lvsm/summary.md |
| OrbitNVS | 2026-03 | Wan2.1-I2V-14B with camera adapters; one image GSO 23.7 vs EscherNet 20.8, SEVA 18.3 | arXiv; no code or weights | best one-image numbers, unconfirmed | 2603.19613 |
| UMAMI | 2025-12 | regression head plus masked autoregressive diffusion head, 271M; RE10K 3 views 31.06 vs LVSM 30.04 | NeurIPS 2025; no weights found | sparse views, not one image | 2512.20107 |
| PE-Field | 2025-10 | DiT for one-image scene NVS | ICLR 2026 submission; weights not confirmed | scenes only | 2510.20385 |
| Aligning misaligned benchmarks for single-view NVS | 2026-10 | says one-image NVS scores are not comparable across papers | abstract only | read before trusting NVS tables | 2610.38349 |
| AmodalCG | 2026-03 | amodal completion with GPT-4o; reports MP3D-A | arXiv; repo a stub | paid API | 2603.28333 |
| ReMAC, Multi-Agent amodal | 2025 | amodal completion by paid VLM agents; no mIoU | arXiv | paid API | 2512.20936, 2509.17757 |
| Amodal SAM, SDAmodal | 2023-26 | amodal masks only, no image | arXiv | masks only | 2604.20748, 2312.17247 |
| OWAAC | 2024-11 | open-world amodal completion, worse than pix2gestalt | arXiv | weaker | 2411.13019 |

## Physics: engines, learned physics, fitting through an engine

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| PaletteSim | 2026-11 | coded free motion (gravity, rigid-body dynamics) plus a learned point correction at anchors (8 box corners), Kabsch back to poses; mass, friction, restitution are inputs; properties and a 2-D engine latent fitted by CEM (80 x 640) with weights frozen; MOVi-B surface error 32.60 cm vs RigidFormer 33.55; w/o free motion 48.15; latent fit lowers real box-toss loss 8.1% (Table rollout-surface, Sec. sysid) | arXiv; project page, repo not checked | closest to a formula plus learned fix with fitted properties | 2611.38697, palettesim/ |
| AP-SysID | 2026-12 | a small frozen MLP reads the last interaction events and outputs friction and centre of mass with uncertainty, rerun after each push: a learned online update | CVPR 2027 template; robot pushing one planar object; no code | the only learned online property update found | 2612.07122 |
| RigPI, D-REX, MotionCore | 2026 | mass and inertia by gradient through Newton from a VLM prior (RigPI); mass through a Gaussian-splat engine (D-REX); learned friction and restitution in a latent simulator for video (MotionCore) | snippets only | not read | 2606.25212, 2603.01151, 2611.08904 |
| Few-shot neural differentiable simulator | 2026-03 | identify MuJoCo contact parameters by CMA-ES on 3 real pushes, generate data, train a mesh GNN; GNN ties the identified MuJoCo | arXiv; numbers in figures; no code | learned only ties an identified engine | 2603.06218 |
| DiffMJX | 2025-06 | differentiable MuJoCo XLA with adaptive steps and contacts-from-distance in the backward pass; penalty contact gives wrong-sign gradients even for a bouncing point; real cube-toss sysid by Adam | ICLR 2026; code martius-lab/diffmjx | gradients through contact need fixing | 2506.14186 |
| NeRD | 2025-08 | engine keeps collision detection, a transformer (history 10) replaces the solver; real ContactNets cube toss 0.018 m vs hand-tuned Warp 0.036 m, ContactNets 0.017 | CoRL 2025; code NVlabs/neural-robot-dynamics | learned step beats untuned engine | 2508.15755 |
| PIN-WM | 2025-04 | own differentiable LCP solver; mass, restitution, friction fitted by gradient from a Gaussian-splat photometric loss, one push trajectory, one object | RSS 2025; no code found | per object fit | 2504.16693 |
| Vysics | 2025-04 | inertia and contact shape from RGB-D plus a contact-violation loss, avoids simulator gradients | RSS 2025; code on page | single object | 2504.18719 |
| LLMPhy | 2024-11 | an LLM writes MuJoCo code and searches mass and friction black-box | AISTATS 2026; code merlresearch/llmphy | per video search | 2411.08027 |
| IPE | 2026-12 | density, friction, stiffness per pixel from video; MuJoCo clips | Apache code, weights | ready property prior | 2612.06280 |
| MuJoCo Warp 4.1 | 2026-12 | MuJoCo batched on the GPU, deterministic flag | Apache-2.0 | engine candidate | - |
| What a Drop Reveals, MoSA | 2026 | real-to-sim of deformables, per scene | not read | no | 2611.34894, 2605.22597 |
| PointZero | 2026-09 | 3D track completion as dynamics pretraining | NeurIPS 2026; release said | whole path at once beats step by step | 2609.19142, pointzero/ |
| 3D Point World Models | 2026-07 | complete the shape, then learn dynamics | arXiv | feed the shape to physics | 2607.00148, pcdyn/ |
| PIT | 2026-04 | end to end through an engine, one-particle toy | arXiv | toy | 2604.16895 |
| MOSIV, ContactGaussian-WM | 2026-03, 2026-02 | physics-world fits through contact | MOSIV ICLR 2026 | per scene | 2603.06022, 2602.11021, contactgaussian_wm/ |
| 3DGSim, NGFF | 2025-26 | learned simulators taught by rendering | not read | idea | - |
| Newton 1.8 | 2026 | engine built on MuJoCo Warp | NVIDIA | ok | - |
| Genesis | 2025 | GPU engine | weak determinism, speed unproven | no | - |
| Isaac Lab | 2025 | robot engine | NVIDIA | heavy | - |
| Dynamic friction of household objects | 2025-10 | measured friction 0.105 to 0.544 | arXiv | range check | 2510.02311 |
| Galileo, GIC | 2015, 2024 | fit on the whole clip | NeurIPS 2015 | not read | 2406.14927 |
| Simultaneous contact and dynamics learning | 2023-10 | learned model on real tosses | not read | learned beats engine | 2310.12054 |
| PAC-NeRF | 2023-03 | gradient fit of physics from video | ICLR 2023 | warm start after contacts | 2303.05512, pac_nerf/ |
| SOLD | 2024-10 | slot world model for control: relational attention across slots, then temporal per slot; own rollout, 15 steps | ICML 2025 | background is one slot | 2410.08822, sold/ |
| OCVP | 2023-02 | slot prediction with object attention and interaction attention split | ICIP 2023 | background is one slot | 2302.11850, ocvp/ |
| SlotFormer | 2022-10 | slot rollout: one transformer over all slots and frames, 6 burn-in, trained on its own 10-step rollout (teacher forcing worse) | ICLR 2023 | error accumulates | 2210.05861, slotformer/ |
| Suh et al. | 2022-02 | simulator gradients are biased through stiff contact | ICML 2022 | not read | 2202.00817 |
| Metz et al. | 2021-11 | gradients fail through long unrolls and contacts | Google | avoid long gradients | 2111.05803, metz_gradients/ |
| Acosta et al. | 2021-10 | real cube tosses replayed in Drake, Bullet, MuJoCo | RA-L 2022 | MuJoCo worst; all miss | 2110.00541, acosta_sim_impacts/ |
| Heiden et al. | 2021-09 | multiple shooting for simulator fits | arXiv | windows fit better | 2109.08815, heiden_multiple_shooting/ |
| ContactNets | 2020-09 | learned contact on real cube tosses | not read | learned beats engine | 2009.11193 |
| Residual contact learners | 2020-09 | learned residual on an engine | not read | learned beats engine | 2009.03994 |
| GNS | 2020-02 | graph network learns particle physics; C = 5 past velocities (1 to 2 is the big gain), random-walk input noise 3e-4 with corrected target, one-step loss; flat walls as clipped distances, other obstacles as boundary particles | DeepMind, ICML 2020 | the standard recipe | 2002.09405, gns/ |
| Interaction Networks | 2016-12 | objects and relations as a graph; walls are static objects (inverse mass 0) | DeepMind, NeurIPS 2016 | origin of object-relation physics | 1612.00222, interaction_networks/ |
| Bounce and Learn | 2019-04 | restitution depends on the material pair | not read | no restitution database | 1904.06827 |
| SAIN, TossingBot | 2019 | learned throwing and pushing | not read | learned beats engine | 1904.06580, 1903.11239 |
| Collins et al. | 2018-11 | motion capture against MuJoCo, PyBullet, V-Rep | not read | rolling worst | 1811.01484 |
| Fazeli et al. | 2017 | contact models against real planar impacts | ICRA 2017 | all fall short | 1710.04979 |
| RiCo | 2026-10 | learned rigid simulator on points: sparse local contacts (4 per point, signed distance), per-object point transformer, 8 anchors get a Verlet correction to constant displacement, Kabsch to one rigid move; 2 past states; MOVi-B 100 frames 0.111 m / 9.54 deg vs RigidFormer 0.161 / 15.33 as RiCo reruns it (Table main-exp); teacher forcing, no noise | ICLR 2027 submission; no code | best MOVi numbers found | 2610.12333, rico/ |
| HopNet | 2024-11 | message passing on a combinatorial complex from meshes; 2 past states; MOVi-B 100 frames 0.176 m (RiCo Table main-exp) | code and checkpoints out (AmauryWEI/hopnet), non-commercial | runnable baseline, needs meshes | 2411.11467, hopnet/ |
| 3DGSim | 2025-26 | learned simulator taught by multi-view video and 3DGS rendering; no poses | not checked | idea | gsim3d/ |
| SDF-Sim | 2024-05 | learned rigid simulator with each object (floor too) as a learned SDF; 2 velocities, one-step loss, noise 0.003 | DeepMind, NeurIPS 2024 | floor as just another object | 2405.14045, sdf_sim/ |
| FIGNet | 2022-12 | mesh learned rigid simulator, face-face contact edges; floor = 2 big triangles flagged kinematic; 2 velocities, one-step loss | DeepMind, ICLR 2023 | RigidFormer's predecessor | 2212.03574, fignet/ |
| HopNet | 2025 | mesh learned rigid simulator, MOVi best before RigidFormer | not read | - | - |
| MP-PDE | 2022-02 | pushforward trick: unroll 2 steps, gradient only through the last | ICLR 2022 | cheap multi-step training | 2202.03376, mp_pde/ |
| MeshGraphNets | 2020-10 | mesh simulator; 0 or 1 past velocities best, more overfits; input noise | DeepMind, ICLR 2021 | history and noise | 2010.03409, meshgraphnets/ |
| PyBullet | - | engine | - | laptop checks only | - |

## Filters, SLAM and bodies over time

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| MOTPose | 2024-03 | RGB video, DETR queries (20 to 30), Hungarian matching, each query a class (no-object included) and 6D pose per frame, 8-frame temporal fusion; YCB-V AUC ADD-S 91.2 at 30 fps | ICRA 2024; no code found | queries to object flag and pose; class-specific, no identity over frames | 2403.09309, motpose/ |
| PF-Track | 2023-02 | online query tracker: track queries kept, detection queries added each frame, past and future reasoning; 3D boxes with yaw; nuScenes val AMOTA 0.479 | CVPR 2023; code out (TRI-ML/PF-Track) | how new objects are born with queries | 2302.03802, pftrack/ |
| MOTR | 2021-05 | track queries carried frame to frame, detect queries give births, tracklet-aware label assignment; 2D boxes | ECCV 2022; code out | the birth mechanism | 2105.03247, motr/ |
| PoET | 2022-11 | single-image 6D pose, queries from a detector's boxes | CoRL 2022; code out | not slots, no video | 2211.14125, poet/ |
| UniSlot | 2026-06 | recurrent slots with an active flag, 2D position and scale, masks; MOVi-C and MOVi-E | arXiv; code out (AmauryWEI/unislot) | objectness flag on slots; no 3D pose | 2606.23436, unislot/ |
| SAVi++ | 2022-06 | slots over video with depth as target; MOVi-E mIoU 47.1; needs first-frame boxes | Google, Apache-2.0 | masks only | 2206.07764, savipp/ |
| DINO-VO | 2026-04 | DPVO with DINO features: 7x7 correlation, flow correction plus weight into sparse BA; 10 L_pose + 0.1 L_flow | arXiv | read by an agent | 2604.04055, dinovo/source |
| DPVO | 2022-08 | patch correlation (7x7, 2 levels) to a flow revision plus weight per edge, 2 Gauss-Newton steps in a differentiable BA; loss 10 L_pose + 0.1 L_flow; poses fixed to truth for the first 1000 steps | NeurIPS 2023, code out | the standard learned-VO loop | 2208.04726, dpvo/source |
| DROID-SLAM | 2021-08 | 4D correlation lookup to a dense flow revision plus confidence, a dense BA layer (Gauss-Newton) gives pose and depth; L_pose plus L_flow every iteration; "unstable and prone to failure if the DBA is not used during training" (supp) | NeurIPS 2021, code out | base of MegaSaM and ViPE | 2108.10869, droid/source |
| RAFT-3D | 2020-12 | two RGB-D frames to a dense SE(3) field with rigid-motion embeddings; FlyingThings3D EPE 0.062 | BSD-3, code out | two frames only | 2012.00726, raft3d/ |
| DynMF2, 4D Primitive-Mache, OVOW, PRC4D | 2025-26 | per-video fits that give rigid motions with membership or per-object 6-DoF paths | arXiv | per video, not learned; abstracts only | 2611.34931, 2512.16564, 2606.31388, 2611.32396 |
| OPPLE, DynaVol, SegAnyMo | 2023-25 | yaw-only objects; per-scene volumes; motion masks | various | no | 2403.03730, 2305.00393, 2503.22268 |
| RoPT | 2026-10 | frozen FoundationPose plus EdgeTAM masks, a GTSAM kinematic factor graph with pose hypotheses, lighting fit, loss check (score, or a jump over 50 mm / 15 deg) and MASt3R re-localization; RGB-D | arXiv, code "will be released" | holds on large motion: YCBInEOAT 16x frames skipped (23 mm / 5.8 deg per frame) ADD/ADD-S 90.9/94.6 vs FoundationPose 38.9/42.0, FoundationPose++ 67.4/79.6 (tab:ycbineoat-cmp); 53.7 vs 23.3 ms | 2610.28962, ropt/source |
| DynamicPose | 2025-08 | FoundationPose made robust to fast motion, no retraining: crop moved by VIO, start translation from a 2D box tracker plus median depth, Kalman filter on rotation with 1 or 3 candidates per axis, hierarchical refinement with FoundationPose's refiner; RGB-D | arXiv; code out, GPL-3.0, FoundationPose weights | own Isaac Sim test (13 YCB, over 1.5 m/s, 3 rad/s): ADD-S/ADD 88.9/75.8 vs FoundationPose 17.1/16.0; about 10 Hz on a 3060 | 2508.11950, dynamicpose/source |
| NovaSplat | 2026-10 | model-free 6D detection: 3DGS onboarding from a phone video, differentiable refinement; BOP-H3 APH3 0.495, 25.6 s | WACV 2027, code out | second on BOP-H3, single image | 2610.13309 |
| GRC-Pose | 2026-09 | prior-free RGB tracking with SAM 3D meshes and VGGT-Omega depth, sequence-level posterior; HOT3D avg AR 34.0 vs FoundationPose 3.4 with the same mesh; about 3.3 s per frame on 4 A100 | preprint | generated shapes, masks still given, offline | 2609.39116 |
| RRTrack | 2026-07 | Cutie mask check, DINOv2 template retrieval for recovery, snap fix (mask centre plus median depth) around frozen FoundationPose, 55 FPS | arXiv; repo up, code and set "will be released" | own fast-motion Isaac set ADD-S AR 73.5 vs FoundationPose 44.2; drone clip 81.7 vs 9.2 | 2607.23669 |
| RGBTrack, GearTrack, FoundationPose++ | 2025 | FoundationPose plus a 2D tracker or mask for x,y, depth for z, Kalman on rotation; re-registration on loss (GearTrack 1200 vs 100 ms a frame) | RGBTrack, GearTrack arXiv; FoundationPose++ repo, no licence | FoundationPose++ YCBInEOAT 16x skipped 67.4 ADD (RoPT's table); RGBTrack worse there | 2506.17119, 2409.19986, teal024/foundationpose-plus-plus |
| PnP-Transformer | 2026-10 | learned solver against EPnP RANSAC on the same matches, unseen BOP objects: 41.2 vs 52.2 AR, so solve with geometry | arXiv; TeX read | fails without texture and on symmetric objects | 2610.26096, pnp_transformer/summary.md |
| GoTrack, Co-op | 2025 | flow-based refiners: GoTrack RGB tracking, Co-op flow plus PnP single image (BOP RGB-D 75.9 vs FoundationPose 73.4) | GoTrack code CC BY-NC, weights 401; Co-op no code; gotrack/summary.md, coop/summary.md | no fast-motion test | 2506.07155, 2503.17731 |
| SALC | 2025-03 | turn of an unseen object between two RGB pictures, no depth, no model: 48 keypoints matched in 3D plus weighted SVD; CO3D 14.2 deg, regressing it 21.97 | CVPR 2025; TeX read | two pictures only, true boxes | 2503.18671, salc/summary.md |
| ProxyPose | 2026-07 | video diffusion LoRA turns one marked pixel into a proxy polyhedron video; RGB only, no mask, mesh or depth; the one paper with SpatialTrackerV2 and CoTracker 3 + Kabsch next to FoundationPose and BundleSDF (level on ADD-S, worse on rotation) | preprint; baselines run by the authors, poses relative to frame 1 | one object per query, clips bounded by the video model; the point-vs-pose head-to-head | 2607.06555, proxypose/summary.md |
| Point2Pose | 2026-04 | several unknown objects tracked causally: one 2D point tracker for all, RANSAC, TSDF, factor graph; recovers after full hiding; HO3D ADD-S 94.6 vs FoundationPose with CAD 97.2; 2 to 10 Hz | ECCV 2026, code out | closest released multi-object tracker, a pipeline | 2604.10415, point2pose/summary.md |
| Orient Anything V2 | 2026-01 | one image to an object's absolute orientation (symmetry aware), and rotation relative to frame 1 from several frames; random pairs median error 28.8 deg LINEMOD, 11.7 OnePose; small rotations median 6 to 8 deg | NeurIPS 2025 spotlight; code and weights out (SpatialVision/Orient-Anything-V2, HF Viglong/Orient-Anything-V2, about 5 GB), no training code | a coarse rotation prior across big turns, too coarse per frame; abstract and tables via search only | 2601.05573 |
| SAM 3 / SAM 3.1 | 2025-11, 2026 | text or click prompted video segmentation, masks per object every frame; SAM 3.1 Object Multiplex runs up to 16 objects in one pass | Meta; code and weights out, SAM Licence | the mask source inside OVOW, WildTrack3D, Agentic Real2Sim, GRC-Pose | 2511.16719 |
| OPT-Pose, MonoTracker, YOPO, Beyond Templates, Moving6DPoSe, PoseStreamer | 2025-26 | RGB or RGB-D unseen-object pose or tracking, named in searches | arXiv or BMVC | named only | not read |
| UniPR | 2026-03 | stereo, all objects in one pass with object queries: pose, scale and shape, about 100x faster | CVPR 2026 | does (a), (b), (c), single frame | 2603.19616 |
| TwinTrack | 2026 | contact physics of a real-to-sim twin fused with a visual tracker, unknown objects, real time | ICRA 2026 | physics through hiding, not read | - |
| WAPR | 2026-10 | its own refiner (trained to 90 deg off) plus small-angle refiner and scorer, not FoundationPose's; has a tracking loop from the last pose, mask-free, several objects batched; BOP Classic-Core unseen AR 0.806 at 0.72 s (v2.1, MUSE), 0.845 at 50 s (ensemble); its README: YCBInEOAT stride 32 ADD recall 100 vs 68.2 | ECCV 2026; code LGPL, weights CC-BY-ND but still 401 (2026-12-13), no training code seen | the fast strong rival to FoundationPose; still needs a mesh and RGB-D | 2610.09535, wapr/summary.md |
| BOP leaderboards | 2026-12 | no tracking task (BOP 2025 has no video task; BOP 2026 adds BOP-Refer, grounding by text); leaders and FoundationPose's rank in '3D tracking benchmarks used in 2026' | top entries mostly without paper | plain FoundationPose row 30 of 92 on Classic-Core unseen | bop.felk.cvut.cz |
| Event6D | 2026 | event camera 6D tracking, over 120 FPS | CVPR 2026 | not for us | - |
| Any6D, UA-Pose | 2025 | Any6D: one anchor image plus an InstantMesh shape, never updated, single-image estimation. UA-Pose: memory of up to 30 posed RGB-D frames (first always kept, new one at 10 deg and seen-IoU 0.5), FoundationPose render and compare; the InstantMesh mesh is replaced by an SDF model trained on tracked frames after 45 deg (Sec 3.5); YCBInEOAT 89.99 vs FoundationPose 68.52 | CVPR 2025, Any6D code out; UA-Pose no code; uapose/summary.md | does (c), masks given | 2503.18673, 2506.07996 |
| 6DOPE-GS | 2024-12 | online model-free tracking: 2D Gaussian surfel model built while tracking, rendered against keyframes (largest-mask frame per view cluster, Sec 3.3); HO3D ADD-S 95.07, YCBInEOAT ADD-S 93.79 / ADD 87.82 vs BundleSDF 92.82 / 84.28; 0.2 s a frame | arXiv, read by an agent | no generator | 2412.01543 |
| WeatherDreamer | 2026-11 | forecast corrected by readings with a learned trust | arXiv | correction idea | 2611.18393 |
| HLOBA | 2026-03 | the trust from forecast and reading uncertainty | arXiv | correction idea | 2603.04395 |
| DynaGSLAM, SegFusion | 2026 | dynamic SLAM with motion prediction | WACV 2026 | not read | - |
| DynoSAM | 2025-01 | object-level dynamic SLAM, per video | arXiv | bodies, no physics | 2501.11893 |
| FoundationPose | 2023-12 | one network tracks a novel rigid object's 6D pose: render at the last pose, crop the frame around it (160x160 RGB+xyz), output turn and move; YCB-Video tracking ADD 96.0, ADD-S 97.9 from the true start | NVlabs, CVPR 2024; code and weights out, research-only licence; no training code | its refiner is our look step; no motion law, no hidden-object handling | 2312.08344, foundationpose/ |
| PBPF | 2022-11 | physics particle filter for pose under occlusion | arXiv | our pick-by-return is its update | 2211.13572 |
| Physically Embodied Gaussian Splatting | 2024-06 | image pushes into an engine | CoRL 2024 | hand-tuned per scene | 2406.10788 |
| Kandukuri et al. | 2023-09 | Kalman filter with a differentiable engine | 3DV 2024 | per video | 2309.15703 |
| Huai et al., Forster et al., VIO survey | 2015-21 | fixed-lag smoothing against filtering | not read | smoothers beat filters | 2102.08596, 1512.02363, 1906.03289 |
| VDO-SLAM | 2020-05 | dynamic SLAM, constant-motion prior | arXiv | bodies, no physics | 2005.11052 |
| ADEPT | 2019 | particle filter with a physics engine, through occlusion | NeurIPS 2019 | old, the same idea | - |
| Strasdat et al., Visual SLAM: why filter? | 2012 | bundle adjustment against filtering | IVC 2012 | BA gives more per compute | strasdat_why_filter/ |
| Duff et al. | 2011 | physics engine inside a particle filter | ICRA 2011 | old, the same idea | - |
| Co-Fusion, MaskFusion, ClusterVO, DynaSLAM II | 2017-21 | dynamic SLAM | not read | not read | - |

Keyframes in trackers: when a frame is added, which ones the current frame uses, pool size (15 Dec 2026; searches.md, "Check: keyframe rules").

| tracker | added when | used for the current frame | pool |
| --- | --- | --- | --- |
| BundleSDF (code, config_ho3d) | frame 0 always; then object rotation at least 5 deg from every keyframe, geodesic ignoring roll about camera z; frame not failed and at least 1/10 of frame 0's depth points | t-1 as reference (fallback: keyframes by covisibility, normals within 70 deg); BA with the 10 keyframes of highest covisibility; pairs only within 90 deg | unbounded, never dropped; 5 non-keyframes in a window |
| BundleTrack (code, config_ycbineoat) | frame 0; rotation at least 10 deg from every keyframe (full geodesic) | BA with keyframe 0 plus greedily the closest in rotation, 15 in all | unbounded; last 5 frames |
| UA-Pose | first frame always; new at 10 deg and seen-IoU 0.5 | FoundationPose render and compare against the memory | up to 30 |
| Point2Pose (appendix) | object rotates over 10 deg from earlier sampled frames, or under 25 visible tracked points; new points kept after 3 stable frames (rotation under 2 deg, move under 1 cm, uncertainty under 0.3) | all keypoints in the map; factor graph over all keyframes | unbounded |
| 6DOPE-GS (Sec 3.3) | the largest-mask frame per view cluster | Gaussian model rendered against keyframes | one per cluster |
| SAM 2 | prompted frame always; every frame enters the recent FIFO | prompted plus 6 most recent, 16 object pointers | 7 masks, FIFO |
| DAM4SAM (Sec 3.2) | recent: every 5 frames, only when the mask is not empty; anchors: also predicted IoU over 0.8, area within 20% of the 10-frame median, and an alternative mask showing a distractor (box ratio under 0.7) | all memory slots | init frame plus 3 anchors (FIFO) plus 3 recent (FIFO) |
| SAMURAI (Sec 3.3; code sam2_base.py, sam2.1_hiera_l.yaml) | looking back from t-1, a frame enters if best IoU over 0.5, object score over 0, motion (KF) score over 0; the look-back stops at 15 valid frames; t-1 is always added | prompted frame plus the 6 most recent valid frames (training-free, SAM 2 weights) | 7 |
| SAM2Long (Sec 3.3, 4.1) | per pathway, looking back from t-1, a frame enters if predicted IoU over 0.3 and object present; attention to each memory frame weighted 0.95 to 1.05 by its object score | the prompted frame plus the N nearest valid frames (N as SAM 2, 6) | 7 per pathway, 3 pathways; training-free |
| SAM 3 (sam3_tracker_base.py) | past frames kept if object score times predicted IoU over 0.01 | prompted frame, t-1 always, plus the most recent passing frames | 7 |
| Cutie / XMem (code, eval_config.yaml) | every 5th frame (mem_every 5) into working memory; frame 0 permanent | working memory: 5 frames (long-term off, the default) FIFO; with long-term on, working memory 5 to 10 frames, then the oldest are compressed to 128 prototypes by most-read (usage counted from attention), long-term capped at 10000 tokens dropping the least used | 5 frames, or 10 plus 10000 tokens |
| DROID-SLAM (train.py, graph_utils.py, Sec 3.4) | training: 7-frame clips sampled so adjacent frames move 8 to 96 px of flow; the frame graph built from ground-truth poses and depth half the time (neighbours within 2 frames plus pairs under 24 px of mean flow, 24 edges), else neighbours within 2 | every edge of the graph in one parallel step | 7 frames |
| KV-Tracker (Sec 3, 4) | object: a frame becomes a keyframe when its azimuth or elevation is at least 10 deg from every keyframe | the new frame attends to the cached keys and values of all keyframes | unbounded, usually under 50 to 60; the cache recomputed in full when one is added |

Object model for tracking: how shape and appearance are stored and how a frame's pose is measured against them (15 Dec 2026; searches.md, "Search: object model with appearance").

| method | stored | updated | pose measured against it | cost | learned or per scene |
| --- | --- | --- | --- | --- | --- |
| FoundationPose (2312.08344) | textured mesh, or from about 16 posed views a neural SDF plus colour turned into a mesh | not updated while tracking | render at the last pose, a learned refiner outputs the move and turn; 2 rounds | about 32 Hz tracking (RTX 3090) | refiner learned once, mesh per object |
| UA-Pose (2506.07996) | generated mesh replaced by a neural SDF plus colour (BundleSDF's), per-vertex uncertainty; up to 30 posed RGB-D frames | frame added at 10 deg and seen-IoU 0.5; SDF retrained (about 30 s) when seen-IoU drops under 0.7 | FoundationPose render and compare, 2 refiner rounds | refiner under 0.02 s a frame | learned refiner, per-scene SDF |
| BundleSDF (2303.14158) | hash grid (4 levels) plus SDF MLP and colour MLP; unbounded keyframe pool | background thread, 300 steps a round, about 6.7 s | LoFTR to t-1, RANSAC, pose graph over 10 keyframes chosen by view overlap, with an SDF term; 7 Gauss-Newton steps | about 10 Hz | per scene |
| 6DOPE-GS (2412.01543) | 2D Gaussian surfels with SH colour; keyframes, one per view cluster | Gaussians and keyframe poses optimised jointly, about every 8 s | per frame from the BundleSDF-style pose graph; the Gaussians only refine keyframe poses | 0.24 s a frame (RTX 4090) | per scene |
| GSGTrack (2412.02267) | 3DGS with SH colour, RGB only, DUSt3R pointmaps for depth | 125 steps a frame | per frame by photometric and silhouette gradient against the Gaussians (up to 100 steps) | not given | per scene |
| GTR (2505.11905) | 3DGS plus keyframes; mesh by TSDF at the end | keyframes by rotation or visibility | TEASER++, ICP, then 3DGS render and compare on simple shapes; explicit loop edge to frame 0 | minutes a sequence | per scene |
| GS-Pose, NovaSplat (2403.10683, 2610.13309) | 3DGS from about 180 views or a phone video | built once offline | single image: retrieval or 3D-3D matching, then render-and-compare gradient on SSIM (NovaSplat adds Chamfer to depth) | about 1 s (GS-Pose); tens of seconds (NovaSplat, the two reads disagree) | per object |
| OnePose++ (2301.07673) | about 15,000 object-frame points with averaged LoFTR features, no colour | SfM from a posed reference video, once | learned 2D-3D attention matching (LoFTR style), PnP RANSAC | 88 ms matcher (V100) | matcher learned once |
| FoundPose (2311.18809) | about 800 templates, about 300 patches each with a 3D point and a DINOv2 feature (256-d), no colour | rendered once | template retrieval, patch nearest neighbour, PnP RANSAC, featuremetric refinement | 1.7 to 2.6 s | training-free |
| FreeZeV2 (2506.09784), SAM-6D (2311.15707) | about 5k surface points with DINOv2 plus geometric features (FreeZeV2); 196 then 2,048 points with ViT features (SAM-6D) | from the CAD model, once | 3D-3D matching and RANSAC (FreeZeV2); attention matrix with background tokens and weighted SVD (SAM-6D) | 1.4 s, 1.4 s | training-free; learned once |
| Point3R (2507.02863) | scene memory of 3D pointers, each a 3D position plus a 768-d feature, growing with the area seen | per frame: new pointers made; one within an adaptive distance of an old one is averaged into it | a pose token attends to the memory, then an MLP | about 0.2 s a frame | feed-forward, 14 datasets |
| CUT3R, TTT3R (2501.12387, 2509.26645) | a state of 768 tokens x 768 | per frame by attention (CUT3R) or as a gradient step with a per-token rate (TTT3R, training-free) | a pose token attends to the state, then an MLP | 17 to 20 FPS | feed-forward; geometry only; drifts on long videos |
| KV-Tracker (2512.22581) | keys and values of all keyframes (pi3), objects masked to black | recomputed in full when a keyframe is added (10 deg azimuth or elevation) | the frame's queries attend to the cache; pose and pointmap read out, no rendering, no chaining | about 27 FPS | training-free on pi3; geometry only |
| tttLRM, LaCT (2602.20160, 2505.23884) | fast weights (a SwiGLU MLP) | a gradient step per batch of views | none, cameras given | 0.3 s for 8 views | feed-forward on Objaverse and DL3DV; decodes Gaussians or RGB |
| Object-X (2506.04789) | per object a 16^3 x 8 latent, decoded to 3D Gaussians | built once from posed views with DINOv2 features | coarse scene retrieval only, no 6D pose | 0.05 s decode | feed-forward on 3RScan |
| TRELLIS, SAM 3D Objects (2412.01506, 2511.16624) | sparse voxels with 8-channel latents (about 20K at 64^3), decoded to Gaussians or mesh | single image, no update | SAM 3D: a head regresses pose, no memory | seconds | feed-forward |
| SAM 2 object pointer | one 256-d token a frame (4 x 64), 16 kept | per frame | none; masks only | | learned |

What the papers show, for a feed-forward network that already carries per-object shape points:
- No 2025-26 paper we found keeps a per-object latent that is updated online, decodes shape and appearance, and measures pose against it. The per-scene trackers (BundleSDF, 6DOPE-GS, GSGTrack, GTR) store colour but optimise per video, and most still take the per-frame pose from matching to t-1 and keyframes, not from the model.
- Pose against a whole-object memory by attention, with no rendering, is shown by Point3R (3D points with features, merged by distance) and CUT3R (a token state), both scene-level, and by KV-Tracker for objects (a keyframe cache, OnePose 5cm-5deg 92.9 vs OnePose++ 87.7).
- Learned 2D-3D matching to object-frame points with features is OnePose++ and SAM-6D.
- Decoding a per-object latent to Gaussians with colour is Object-X and TRELLIS (one shot); updating such a state online and decoding Gaussians is tttLRM (scenes, cameras given).
- Read first: Point3R (its pointer memory is points with features in a fixed frame, the closest to our 256 points), KV-Tracker (the object case, keyframes as the memory), then Object-X or TRELLIS for the decoder to Gaussians and colour.

### Recovering a lost rigid object, smarter than many fixed starts (18 Dec 2026)

Question: how 2025-26 object pose trackers recover after losing a rigid object, against FoundationPose's fixed grid plus learned scorer.

| method | when it re-guesses | how guesses are made | how one is picked | numbers |
| --- | --- | --- | --- | --- |
| FoundationPose (2312.08344) | never in tracking; one guess (last pose), 1-2 refine rounds | estimation only: 42 views x 6 in-plane turns = 252 in code (504 in the paper), one translation | render-vs-crop RGB-D scorer with attention across guesses, triplet loss | 1.3 s per object for estimation |
| ICG+ (opra2025ral, icgplus/source) | every frame a cycle check: keyframe matches lifted to the model frame must agree; under 10 inliers on every keyframe means lost | SuperPoint matches to 20 keyframes (farthest-point over view directions) x 16 crops, TEASER++ | most inliers, then one tracking step, accepted only if the check passes; else retry next frame | ADD 50.9 to 83.7 with recovery, fast motion 47.6 to 89.0, occluded 54.0 to 78.7 (tab:inhouse_accuracy); 210 ms per recovery frame, 12x a normal one; only recovers to views seen before |
| RoPT (2610.28962) | scorer above 140 (normally about 100), or a jump over 50 mm / 15 deg | 4 starts every frame from a factor-graph motion forecast; on loss MASt3R render-to-frame matches plus PnP RANSAC | FoundationPose scorer | YCBInEOAT 16x skip ADD 38.0 (FoundationPose) to 90.9; 53.7 vs 23.3 ms |
| RRTrack (2607.23669) | mask precision against a Cutie mask under an adaptive EMA-MAD floor, small mask, or stagnation | DINOv2 CLS retrieval, top 3 from 256 offline renders and top 3 from up to 64 online anchors | refined and ranked by FoundationPose, accepted if mask precision passes | 72 lost-reappear events: success 0.722; 0.681 without online anchors, 0.639 without the adaptive floor (Table IV); 18 vs 32 ms |
| RGBTrack (2506.17119) | too few mask pixels or a translation jump | a Kalman filter carries the pose through the loss; then 20 rotations around its prediction (vs 252) | FoundationPose scorer | ClearPose recall 0.044 to 0.616 |
| WAPR (2610.09535) | single image | 12 uniform rotations; a wide-angle refiner fixes starts up to 90 deg off | FoundationPose scorer | BOP core, under 1 s per image (abstract; table not read) |
| WALDO (2511.15874) | single image | geometric-transformer 3D-3D matches, SVD per sample, K=8 best (ablated 1 to 32) | mean point distance, then confidence after refinement | BOP-Core UAR 0.56 at 1.5 s vs FoundationPose 0.57 at 29.3 s |

Pattern:
- When: a cheap check every frame; re-guess only after a flagged loss (ICG+, RoPT, RRTrack, RGBTrack, and SLAM's relocalization). Nobody re-guesses every frame from a fixed grid.
- How: guesses come from the data. Matches to stored keyframes or renders, lifted to 3D and fitted robustly (ICG+, RoPT, WALDO, SLAM), or retrieval (RRTrack), or a few around a motion forecast (RoPT 4, RGBTrack 20). A small fixed set still works when the refiner has a wide basin (WAPR, 12 starts, 90 deg).
- Pick: inlier count of a geometric fit, verified by the same check (ICG+, SLAM), or a learned scorer that compares a render with the image (RoPT, RRTrack, WAPR). No leader picks from hand-made summary numbers without the image.
- While hidden: carry a motion forecast and wait (RoPT, RGBTrack, ICG+ retries every frame); Point2Pose has no loss test, its long 2D tracks reattach hidden points when they reappear (Mustard ADD-S 93.8 vs 38.5 short horizon).

Mapped to our stage 2 (Pi4 flow and features, known mesh, depth), the standard recipe is ICG+'s, with Pi4 matches in place of SuperPoint:
- every frame, the normal track: keyframe flow fit plus ICP;
- check: Pi4 matches from the stored keyframes to this frame, lifted with depth to the body frame by the current pose and by each keyframe's pose, must agree within a distance on at least 10 points of some keyframe; pass means accept and maybe store a keyframe;
- fail: from about 20 keyframes spread over view directions, lift the matches, fit with RANSAC (or TEASER++), take the fit with most inliers, refine by ICP, accept only if the check passes; otherwise carry a constant-velocity forecast and retry next frame.
- This drops the 24 cube turns and the 15-number MLP. It cannot help body-frames with under 16 seen points, which fail the check and get the forecast, as in RoPT and RGBTrack. ICG+ only recovers to views seen before, as our keyframes would. Whether it beats 0.913 / 0.747 is not known.

### Pose guesses by matching DINOv2 features to the mesh's points: FreeZe, FreeZeV2, FoundPose (18 Dec 2026)

Read from the TeX (freeze/source, freezev2/source, foundpose/source).

| | FreeZe (2312.00947, ECCV 2024) | FreeZeV2 (2506.09784, BOP 2024 best unseen RGB-D) | FoundPose (2311.18809, ECCV 2024) |
| --- | --- | --- | --- |
| DINOv2 | ViT-G, 224x224 crop, 16x16 patches upsampled bilinearly, PCA 1536 to 64 | ViT-G, intermediate layers as in FoundPose, PCA, fused feature 128 | ViT-L/14 with registers, layer 18 of 23, 420x420 crop (30x30 patches), PCA 256 |
| geometric feature | GeDi, 32-d at radii 30% and 40% of the diameter, concatenated | same | none (RGB to 2D-3D, PnP) |
| model points | 5k surface points; renders of the textured mesh (RGB-D), rendered depth to point cloud, nearest point, plain average over views | 5k; 162 renders (CNOS viewpoints), object about 50% of a 480x480 image; only points seen in at least 18 views kept; weighted average | 800 templates (about 25 deg apart), black background, fixed light; matched to the one best-retrieved template |
| frame points | 1k from the masked depth | up to 256 from a 16x16 grid in the mask's box (sparse, with visual and GeDi features), 3k dense for ICP | patch centres in the crop |
| matching | nearest in fused feature space inside RANSAC | top-k=10 per frame point, cosine (k=1: 74.7, k=10: 75.4 AR) | kNN of patch descriptors |
| RANSAC | triplets, then ICP and a symmetry-aware refinement | 10,000 iterations on GPU, triplets, a pre-check on edge lengths, SVD, inliers at 3% of the diameter; scored by the sum of feature cosine over inliers; one best per mask, then ICP (3% threshold) | PnP RANSAC, 200 to 800 iterations make little difference; 5 templates retrieved |
| speed | 2.72 s per image with masks | 1.5 s per image (A40) | about 1.7 s ViT-L, 1.3 s ViT-S |

What matters, by their ablations:
- Geometry beats vision on BOP, and the two fused beat either (FreeZe tab:ablations, LM-O, no ICP): GeDi alone 56.5, DINOv2 ViT-G alone 39.6, fused 64.7, plus ICP 69.0. DINOv2 size: S 31.9, B 33.7, L 36.8, G 39.6. LM-O is mostly low texture; no ablation on textured objects only.
- Layer: FoundPose tab:ablations, ViT-L layer 18 37.2 vs last layer 23.5 AR; ViT-S layer 9 34.0 vs layer 11 23.7. Intermediate layers keep which side of the object a patch is on; the last layer blends sides together (fig. dino_feats).
- Scoring RANSAC fits by feature cosine over inliers, not plain inlier count: 73.2 vs 75.4 AR (FreeZeV2 tab:topk_results, rows 2 and 8).
- Every paper renders the textured mesh. None tests a splat of coloured points against a mesh render, so we have nothing read on whether that shortcut hurts.

### Tracking a known object against features stored on its 3D points (19 Dec 2026)

The question: replace correct (render and compare, needs a mesh) by matching features kept on the cube's filled cells to the new frame's feature map and depth, solving the pose, refreshing the cells seen.

| Paper | Matching | Features | Stored features | Result |
|---|---|---|---|---|
| FoundPose 2311.18809 | patch kNN, EPnP RANSAC (400 it, 10 px), then featuremetric LM (Barron loss, 30 it) | DINOv2 ViT-L layer 18, PCA 256, 30x30 patches on a 420 crop | from one template, no averaging | BOP-7 AR coarse 37.2, plus featuremetric 42.6, plus MegaPose 54.7 (tex/mainresults.tex); training-free |
| GigaPose 2311.14155 | one 2D-2D patch pair gives 4 DoF, RANSAC at 14 px | fine-tuned DINOv2-L, 16x16 on 224 crops | offline templates | coarse 26.8 AR, 0.4 s; without fine-tuning 19.0 vs 28.7 |
| AlignPose 2512.20538 | multi-view featuremetric LM, Barron loss, 30 it | DINOv2-L layer 18, upsampled bilinearly, PCA 256; DINOv3-L on par | re-rendered online at the current pose, lifted by rendered depth | YCB-V AR from Co-op 69.7 to 83.8, T-LESS 68.2 to 89.6 (4 views); online beats offline templates, 83.8 vs 82.3; training-free |
| VPT 2612.16380 | voxel to pixel regression, EPnP RANSAC | DINOv2 on TRELLIS 64³ voxels | offline, fixed | BOP-7 AR 64.6 vs Co-op 58.4; no code, not tracking |
| STDLoc 2503.19358 | sparse NN then PnP, then dense matching on the rendered feature map, lifted by rendered depth | SuperPoint features on Gaussians | fixed map fit per scene | Cambridge dense with features 10.1 cm vs with RGB 15.3 cm |
| PixLoc 2103.09213 | feature-metric LM, coarse to fine | trained UNet, strides 1/4/16 | fixed reference | AUC 25 cm: photometric 1.2, deep features 13.2, trained through the optimiser 49.2, full 59.8; small basin |
| ICG+ 2607.23468 | keyframe SuperPoint matches lifted to the model, region and depth terms, Gauss-Newton | SuperPoint | frozen keyframes, entered by a cycle check (10 inliers), 9 recent at 10 deg plus a view-sphere store | YCBInEOAT 93.14 vs FoundationPose 93.09, 57.6 Hz, no learned refiner |

Refreshing stored features, from what was read:
- No 2024-26 tracker read refreshes per-point features by a running mean or EMA. Point trackers keep the query-frame feature fixed (CoTracker3, TAPIP3D, LocoTrack).
- Track-On keeps the first feature plus a learned FIFO memory (12, extended to 48): DAVIS AJ none 52.0, both memories 64.9.
- PixSfM keeps one fixed reference per track (closest to the robust mean); fixing it "reduces the drift of the points significantly".
- MFT: anchor only and chain only both AJ 38.3, anchor plus chain 46.4.
- Matthews et al. 2004 (template update problem): naive update drifts; keeping the first template and re-aligning to it with a gate works.
- Point3R replaces with a plain mean, no anchor; its fusion ablation is near-neutral.
- Nothing 2025-26 found tracks frame to frame against stored per-point features and beats FoundationPose on YCB-V, YCBInEOAT, HO3D or BOP.

### Finding moving objects with a moving camera: what the network is fed (18 Dec 2026)

The question: feed the finder (a) flow lifted to 3D world motion with depth and camera, (b) raw 2D flow, depth and camera and let it learn, (c) both, or (d) 2D flow only.

| Method | What the network is fed | Kind | Numbers |
|---|---|---|---|
| GMOS (2605.30352, May 2026) | RGB only, 5 frames through a frozen π3 encoder, plus SAM2 encoder features | (b), implicit | UVOS DAVIS16 J 90.1; MoCA 0.837 vs SegAnyMo 0.675 |
| GeoMotion (2602.21810, Feb 2026) | π3 features and π3 camera features, plus RAFT flow through a CNN; no depth, no explicit ego-motion removal | (b) | DAVIS16-M J&F 83.9 (Tab. 1) |
| SegAnyMo (2503.22268, CVPR 2025) | BootsTAP 2D tracks (u, v, visibility, confidence), Depth-Anything depth, and their frame-to-frame differences; no camera | (b) without camera | DAVIS16-M J&F 89.5, DAVIS17-M 80.5 |
| RoMo (2411.18650, ICCV 2025) | Sampson distance to a RANSAC fundamental matrix from RAFT flow, as sparse labels for an MLP on SAM2 features; no depth | (a) in 2D (epipolar residual) | DAVIS16 IoU 77.3 |
| MegaSaM (2412.04463, CVPR 2025) | RGB and the flow network's features; 1/8-res motion map, trained on Kubric, used only to downweight BA | (d)-like | no segmentation numbers |
| RigidMask (2101.03694, CVPR 2021) | 4 rigidity cost maps (Sampson, rotation homography, 3D plane+parallax, depth contrast) and 8-ch rotation-removed scene flow with flow and expansion uncertainty | (c) | KITTI-SF obj 89.5 (Tab. 4) |
| Dynamo-Depth (2310.18887, NeurIPS 2023) | mask net sees only the two RGB frames; ego-motion removed inside the model, F_I = M·(F_C − F_R) | (a) inside the loss | motion F1 Waymo 71.8 |
| Dave et al. (1902.03715) | RGB stream plus raw 2D flow stream (Mask R-CNN), flow stream trained on FlyingThings3D | (d) | FBMS SOTA in 2019 |
| VGGT4D (2511.19971) | training-free, VGGT attention Gram maps, then depth and photometric reprojection with VGGT depth and poses | (a) as refinement | DAVIS16 JM 62.1, weak |

Ablations on the cue:
- GeoMotion Tab. 3, DAVIS17 J&F: π3 features alone 67.9, plus camera 74.2, plus flow 74.7, plus both 80.2, all 81.4. Flow and camera each help, together more.
- SegAnyMo ablation table: without depth DAVIS17-M 69.2 vs 80.5, DAVIS16-M 82.5 vs 89.1; without tracks about 20.
- RigidMask Tab. 4, KITTI obj / Sintel bg: full 89.5 / 84.6; without cost maps 88.7 / 76.8; without uncertainty 85.1 / 77.3; without monocular depth 84.5 / 76.1.
- GMOS: adding static Mannequin Challenge clips cuts false positives from depth parallax (appendix, dataset ablation).
- No paper compares (a) against (b) with the same depth and camera.

Pattern: the 2025-26 leaders feed raw 2D motion (flow or tracks) plus geometry (depth, or a 4D model's features with its camera) and let the network learn to remove ego-motion, i.e. (b). None feeds lifted world motion. Their stated reason (GeoMotion intro, SegAnyMo intro) is that precomputed geometric cues from noisy monocular depth and pose carry their errors into the mask; RigidMask, the one (c), feeds the residual maps together with uncertainty, and the uncertainty is worth 4.4 points on KITTI.

What 2D flow alone cannot see (RigidMask, geometric analysis section and its ambiguity figure): a point moving along its epipolar line, e.g. a car ahead moving with the camera, matches the background's 2D motion; only depth (their depth contrast cost) or 3D flow direction separates it.

What lifting loses, and how papers handle it:
- Pixels hidden at the other frame: flow is wrong there. RoMo drops them by a forward-backward cycle check; SegAnyMo masks invisible or low-confidence track points.
- Bad depth: RigidMask excludes pixels where flow-triangulated depth disagrees with monocular depth and feeds flow and expansion uncertainty as channels; VGGT4D says poor depth makes its reprojection step unreliable.
- Resolution: MegaSaM predicts motion at 1/8 resolution; GeoMotion and SegAnyMo are coarse and refined by SAM2.
- Training with true vs estimated flow: Dave et al. train on true flow first, then fine-tune on FlowNet2 flow, +2.7 (Sec. 5.1).

Humans (flow parsing): Rushton and Warren 2005 (Current Biology 15:R542), Warren and Rushton 2009 (Vision Research): the brain subtracts the global flow due to self-motion and sees what is left as object motion, i.e. (a); static depth cues help the subtraction (2009).

### Tracking by detection, fast motion: what the 2025 and 2026 leaders do (20 Dec 2026)

Question: how detection-every-frame multi-object trackers handle objects that jump several box widths, and how a re-found object is matched to its old track.

Answer: none searches a window. The detector runs on the whole frame and the Kalman prediction is used only inside the cost. Fast jumps are fixed in the cost: box expansion (C-BIoU 60.6, Deep-EIoU, ARC-SORT) or mutual-best matching over all detections (TrackTrack 66.5 DanceTrack test). Re-found objects keep their track by a lost buffer (30 to 60 frames), IoU plus appearance cosine, and a stricter rule for new tracks (TAI). Self-reported numbers, not verified.

| Method | Id | Summary |
| --- | --- | --- |
| TDLP, learned link score over box history and all objects, no motion gate (DanceTrack 70.1, boxes only 67.8) | 2512.22105 | tdlp/summary.md |
| CAMELTrack, learned embedding of tracklets and detections, 42.6M, 1 h training (DanceTrack 66.1 to 69.3, SportsMOT 80.4) | 2505.01257 | cameltrack/summary.md |
| MeMoSORT, learned Kalman residual plus hand Mo-IoU (DanceTrack 67.9) | 2508.09796 | memosort/summary.md |
| PlugTrack, learned blend of Kalman and a learned predictor, 0.54M; Kalman is better on 34% of DanceTrack and 60% of MOT17 tracklets; +1.0 to 1.5 HOTA | 2511.13105 | plugtrack/summary.md |
| MATR, query tracker that predicts each box from the image, +1M (DanceTrack 71.3 with extra data; gain over MOTR, not Kalman) | 2509.21715 | matr/summary.md |
| TrackSSM, Mamba encoder plus flow-SSM decoder on 3 to 5 past boxes, 5.1M; same detector: DanceTrack Kalman 47.1, DiffMOT 53.7, TrackSSM 53.8; MOT17 Kalman 75.0 vs 74.9 | 2409.00487 | trackssm/summary.md |
| DeepMoveSORT, TransFilter on buffered box history (DanceTrack val Kalman 57.4, TransFilter 62.2) | 2407.00738 | deepmovesort/summary.md |
| MambaMOT, 0.2M Mamba box predictor (DanceTrack val Kalman 47.8, Transformer 51.8, Mamba 52.1) | 2403.10826 | mambamot/summary.md |
| DiffMOT, one-step diffusion box predictor on 5 past boxes (DanceTrack val Kalman 46.8, D2MP 55.7, Tab T5) | 2403.02075 | diffmot/summary.md |
| TrackTrack, CVPR 2025 (DanceTrack 66.5, MOT17 67.1) | no arXiv, github kamkyu94/TrackTrack | tracktrack/summary.md |
| ARC-SORT, leader tables for SportsMOT and DanceTrack | 2610.22306 | arcsort/summary.md |
| Deep-EIoU, expansion IoU | 2306.13074 | deep_eiou/summary.md |
| C-BIoU, buffered IoU | 2211.14317 | cbiou/summary.md |
| Hybrid-SORT | 2308.00783 | hybridsort/summary.md |
| Deep OC-SORT | 2302.11813 | deep_ocsort/summary.md |
| BoT-SORT | 2206.14651 | botsort/summary.md |
| OC-SORT | 2203.14360 | ocsort/summary.md |
| ByteTrack | 2110.06864 | bytetrack/summary.md |
| Ultralytics tracker defaults | github ultralytics | ultralytics_track/summary.md |
| MOT survey 2026, hyperparameter study 2026 (unpacked, not read) | 2609.08265, 2609.12261 | none |

### Big frame-to-frame motion in model-based 6D tracking: what the leaders do (18 Dec 2026)

Question: our correct step (known shape, RGB-D, true depth and camera) meets Kubric jumps of median 7 cm / 2 deg, 90th percentile 45 cm / 16 deg a frame. FoundationPose's refiner, trained on 2/2/5 cm and 20 deg offsets, scored no better than our guesses + ICP + picker. What do the 2025-2026 leaders do?

Answer: they keep a learned render-and-compare refiner, but fix its start, not its training range. Each frame gets a few starts: the last pose, plus one whose translation (and so the crop) comes from the current frame's mask or 2D box and depth, plus a motion-forecast rotation; the refiner runs on each and a learned scorer picks. Only WAPR widens the training range (to 90 deg), and its weights are not downloadable.

| | Refiner input | Starts each frame | Output | Training offsets | Iterations | Weights / training code |
|---|---|---|---|---|---|---|
| FoundationPose (CVPR 2024), suppl. | render and frame both cropped at the guess, 160x160 RGB + xyz | last pose only | turn and move, L2 | 2, 2, 5 cm, 20 deg | 1 in tracking (5 in estimation) | weights yes, research licence; no training code |
| WAPR (ECCV 2026), tracking.py | same, crop 1.2x diameter, + mask | last pose and a centre pose (same turn, translation from a propagated 2D region + depth); a wide refiner (3 updates) then a small-correction refiner (2) on each, 6 candidates | rotation vector and move, angle-balanced L1 | up to 90 deg | 3 + 2 | code LGPL; weights CC-BY-ND but 401; no training code |
| RoPT (2610.28962), Sec. 3.3 | frozen FoundationPose, crop from an EdgeTAM mask | 4: last pose; constant-velocity forecast; forecast turn + mask translation; last turn + mask translation. Scorer picks | as FoundationPose | as FoundationPose | as FoundationPose | code "will be released" |
| DynamicPose (2508.11950) | frozen FoundationPose, crop moved by VIO | translation from a 2D box tracker + median depth; Kalman turn forecast with 1 or 3 candidates per axis. Scorer, then a coarse-to-fine refine | as FoundationPose | as FoundationPose | hierarchical | GPL-3.0, code out |
| FoundationPose++, RGBTrack, GearTrack, RRTrack | frozen FoundationPose | x, y from a 2D tracker or mask, z from depth; Kalman on rotation (RRTrack: snap fix plus DINOv2 retrieval) | as FoundationPose | as FoundationPose | as FoundationPose | code out |
| GoTrack (CVPR 2025) | frozen DINOv2 + CroCo decoder, flow then PnP | last pose; refiner rerun only when the RAFT inlier ratio falls below 0.8 | flow + PnP | 15 deg, 15 mm | 5 | CC BY-NC, no training code |
| MegaPose / GenFlow / DeepIM / se(3)-TrackNet | render and crop | last pose | turn and move | about 1-2, 1-2, 5 cm, 15 deg | 1 to 5 | MegaPose has open training code (Apache, not rechecked this session) |

Evidence that the start is what fails (RoPT Tab. ablation, YCBInEOAT, ADD, frames skipped 1x / 16x; 16x is about 23 mm / 5.8 deg a frame):
- FoundationPose alone: 91.97 / 37.97.
- mask-derived translation only: 69.91 / 72.21 (fixes big jumps, hurts small ones).
- 4 starts (last pose and mask translation, both turns) + scorer: 91.96 / 81.76.
- + re-localisation when lost: 92.02 / 90.85.

WAPR's own numbers: YCBInEOAT at stride 32, ADD 100 vs FoundationPose 68.2 (README demo only); refiner-only AR on LM-O / YCB-V 75.5 / 89.3 vs 67.4 / 80.8.

For Kubric: 16 deg at the 90th percentile is inside FoundationPose's 20 deg training range, but 45 cm is far outside its 2 cm, so the crop is built in the wrong place. That is the failure DynamicPose names first (the crop from the last pose drifts off the object), and the one the mask-translation start fixes.

Recommendation: WAPR's tracking loop (two starts, last pose and mask centre + depth, refine each, score), run today with FoundationPose's released refiner and scorer the way RoPT and DynamicPose do. If rotation jumps still fail, add RoPT's forecast-turn starts. To train our own refiner for wider motion, WAPR's 90 deg range and angle-balanced loss is the recipe; MegaPose's open training code is the only one to start from.

Not read: Event6D (2603.28045) and TORVIC (2612.27560), which use event cameras for fast motion.

### One frame to a placed shape: which models (18 Dec 2026)

Question: from one masked RGB frame plus metric depth and K, which 2025-2026 model gives the object's full shape (and colour) already placed in the camera frame, metric, with released weights that fit an 8 GB laptop or an A100?

| Model | Depth in | Output | Placed CD (authors') | Weights, licence | Memory, time |
|---|---|---|---|---|---|
| Trac3R (2611.39800) | masked depth + K, back-projected as tracers | metric mesh in camera frame + Sim(3), no colour | best on tab:synthetic, tab:bop, tab:handal (YCB-V 4.68 mm median vs SAM 3D 7.59) | open, HF minghanz/Trac3R, Hunyuan 2.1 community | not stated; 2.75 s (tab:runtime) |
| SAM 3D Objects (2511.16624) | optional pointmap (MoGe by default), K inferred | shape + colour + R, t, s as one token | 7.16 % on Toys4K vs Trac3R 2.26 (Trac3R tab:synthetic); ADT ADD-S@0.1 0.767 (SAM 3D Table 3) | gated, SAM licence | at least 32 GB; 4.96 s |
| 3D-Fixer (2604.04406) | scene points | in-place completion, no pose step | MIDI CD_O 0.060, box IoU 0.492 (tab:midi_res); not compared with SAM 3D or Trac3R | Apache-2.0; our step 5000 fine-tune | at least 24 GB; 30 s on a 5090 |
| Pixal3D (2605.10922) | none, RGBA only | pixel-aligned TRELLIS.2 shape | close to Trac3R on synthetic, behind on real (tab:bop, tab:handal) | MIT | --low_vram; 12.37 s |
| CODA (2609.25654) | RGB-D + K + box | TRELLIS.2 scene, pixel-aligned | HomebrewedDB pose retention 0.785 vs SAM 3D 0.357 | no code found | 5.59 s on a 4090 |
| TRELLIS.2 + alignment | none | canonical shape + colour, needs a pose step | Hunyuan3D-2.1 + FoundationPose, the same kind of pipeline, is far behind on HANDAL (14.27 mm vs 7.10, tab:handal) | installed on the laptop | |

Recommendation: Trac3R (trac3r/summary.md). It takes exactly our input and returns the mesh in the camera frame, metric, with its Sim(3), beats SAM 3D, Pixal3D and ShapeR on placed CD, and has open ungated weights at 2.75 s an object. Not known: GPU memory (an A100 is safe; the 8 GB laptop is unverified), colour (it gives none), how it compares with our 3D-Fixer, and how its mesh goes into the TRELLIS.2 cube.

### One image to a scene of separate whole objects: benchmark and leaders (18 Dec 2026)

Question: the 2025-2026 state of the art for one image to a 3D scene of separate whole objects (each full shape and its place), networks and chains, on a shared benchmark.

The shared benchmark is MIDI's 3D-FRONT test split (last 1000 rooms, GT instance masks given), used by MIDI, 3D-Fixer, Bri3D, DistScene and VibeShaping; BlendSwap (9 scenes) is second. There is no leaderboard: every paper reruns its baselines with its own scaling, so MIDI's scene CD is 0.080 in MIDI, 2.14 x100 in Bri3D, 0.155 in DistScene, 0.028 in VibeShaping. Compare only within a table.

Bri3D tab:scene_metrics, 3D-FRONT (newest wide table; CD x100, lower better; F and IoU higher better):

| Method | CD-S | CD-O | F-S | F-O | Box IoU | Kind | Input | Release |
|---|---|---|---|---|---|---|---|---|
| Bri3D (2611.07961) | 0.87 | 1.72 | 96.12 | 95.33 | 0.754 | trained scaffold over all objects, then per-object refine on frozen TRELLIS | image + masks | no code found |
| SAM 3D Objects | 2.11 | 2.76 | 92.34 | 89.72 | 0.627 | chain, one run per mask | image + mask (pointmap inside) | gated SAM licence |
| MIDI-3D | 2.14 | 2.81 | 92.20 | 89.57 | 0.624 | one network, attention across objects | image + masks | Apache-2.0 weights, no training code |
| SceneGen | 6.11 | 7.07 | 87.72 | 87.73 | 0.538 | one network, one pass | image + masks | MIT |
| PartCrafter | 7.05 | - | 85.66 | - | - | one network, parts as objects | image | MIT |
| Gen3DSR | 8.21 | 17.18 | 79.07 | 60.41 | 0.446 | chain | image | not checked |
| DepR | 9.07 | 18.81 | 78.91 | 56.15 | 0.394 | chain, depth-guided | image | not checked |

DistScene tab:indoor_geometry, 3D-FRONT (adds 3D-Fixer and TRELLIS.2): CD-S / F-S / CD-O / F-O / IoU: DistScene 0.088 / 71.59 / 0.153 / 51.64 / 0.369; 3D-Fixer 0.130 / 65.08 / 0.170 / 48.10 / 0.353; SAM 3D 0.149 / 59.79 / 0.161 / 49.72 / 0.210; TRELLIS.2 0.144 / 54.19 / 0.248 / 31.07 / 0.147; SceneGen 0.150 / 51.40 / 0.190 / 40.88 / 0.122; MIDI 0.155 / 53.46 / 0.216 / 36.26 / 0.164; Gen3DSR 0.380 / 26.45 / 0.261 / 28.73 / 0.071. DistScene (2610.06960) is one TRELLIS.2 + LoRA model that makes the room and all objects in one frame, then refines each object; it outputs the floor and walls too; project page only.

3D-Fixer tab:midi_res (9 methods, older rows from MIDI): 3D-Fixer 0.042 / 78.67 / 0.060 / 67.46 / 0.492 vs MIDI 0.080 / 50.19 / 0.103 / 53.58 / 0.518.

Others: Mira-Scene (MIT, weights and training code) leads layout on BlendSwap, 3D-IoU 0.727 vs SAM 3D 0.520, MIDI 0.229 (tab:all_comparison), per-object DiT plus alignment to a point map. VibeShaping (2612.11034, no code) leads BlendSwap CD-S 0.033 (tab:reconstruction-comparison), but MIDI stays best in-domain on 3D-FRONT there. CODA (2609.25654, RGB-D, no code) is not on 3D-FRONT. SceneTransporter (2602.22785, ICLR 2026, one network without masks) reports only ULIP/Uni3D scores. REST3D (2605.30338, repo ShirleyMaxx/REST3D) appears as a baseline in VibeShaping.

Best: Bri3D and DistScene report the best numbers but have no code. Best usable: 3D-Fixer (Apache-2.0, beats MIDI, SAM 3D behind it in DistScene's table on scene CD), with Mira-Scene (MIT) for layout.

PixARMesh (2603.05888, pixarmesh/) writes the objects one after another as meshes, but takes masks from Grounded-SAM and depth from Depth Pro; true masks lift scene F from 33.55 to 46.15, true depth to 39.04, everything true 68.48 (tab:ablation_error_scene).

## 3D tracking benchmarks used in 2026, and who leads them (15 Dec 2026)

Benchmarks used, counted in 76 papers from 2026 (arXiv listings and full text; venue as written on arXiv; searches.md, "Search: object pose benchmarks 2026"). 15 papers are tracking papers; about 10 of them use only their own data (event cameras, drones, in-hand).

| benchmark | single-image papers | tracking papers | metric |
| --- | --- | --- | --- |
| BOP Classic-Core sets (LM-O 16, YCB-V 14, TUD-L 12, T-LESS 11, IC-BIN 8, ITODD 8, HB 6) | up to 16 | 0 | BOP AR |
| LINEMOD | 10 | 1 | ADD(-S) 0.1d |
| REAL275 / CAMERA25 / HouseCat6D / Wild6D (category level) | 17 / 8 / 13 / 3 | 0 | IoU, 5 deg 2 cm |
| YCBInEOAT | 0 | 6 | ADD, ADD-S AUC |
| HO3D | 1 | 4 | ADD, ADD-S AUC, chamfer |
| YCB-Video tracking | - | 4 | ADD, ADD-S AUC |
| Fast-YCB, HOPE-Video | 0 | 2, 2 | ADD-S AUC |
| HOT3D / HOPEv2 / HANDAL (BOP-H3) | 1 / 2 / 2 | 1 / 0 / 0 | BOP AP |
| Toyota-Light, OnePose-LowTexture, DexYCB, ADT | 4, 1, 0, 0 | 0, 0, 1, 0 | |

So the used tracking sets are YCBInEOAT, HO3D and YCB-Video; the used single-image set is BOP Classic-Core. No HOT3D tracking leaderboard or challenge exists, and BOP has no tracking task.

YCBInEOAT, CAD given unless model-free, RGB-D, true first pose (ADD-S / ADD AUC).

| # | method | ADD-S / ADD | compares each frame against | source |
| --- | --- | --- | --- | --- |
| 1 | ICG+ with texture and recovery (2607.23468, RA-L, icgplus/summary.md) | 96.57 / 93.14 | up to 10 keyframes (SuperPoint) and the CAD; Tukey fit, no network; 57.6 Hz | its Table II |
| 2 | FoundationPose | 96.42 / 93.09 | a render of the mesh at the last pose | FP Table 3 |
| 3 | se(3)-TrackNet | 95.53 / 92.66 | a render at the last pose, trained per object | FP Table 3 |
| 4 | RoPT (2610.28962) | 95.14 / 92.02 | FoundationPose renders at forecast poses, factor graph | its table, original rate |
| 5 | ICG+ | 96.35 / 90.79 | the CAD (region and depth) | 2607.23468 Table II |
| 6 | Compact pose graph (2610.11815, cpgraph/summary.md), model-free | 94.4 / 88.8 | t-1 and keyframes (RoMa v2), iSAM2, no object model; 10 fps | its Table 1, own length |
| 7 | UA-Pose, model-free | 93.82 / 88.38 | the completed SDF model by FoundationPose render and compare | its Table 5 |
| 8 | 6DOPE-GS, model-free | 93.79 / 87.82 | keyframes, then the Gaussians | its Table 1 |

YCBInEOAT with frames skipped (RoPT's protocol, 2610.28962), ADD at 23.2 mm per frame: RoPT 90.85, FoundationPose++ 67.37, FoundationPose 38.87, se(3)-TrackNet 23.39, RGBTrack 12.05. FoundationPose leads at the original rate and falls fastest with speed.

HO3D, 13 BundleSDF clips, RGB-D (ADD-S / ADD, chamfer cm). The order depends on who ran it: FoundationPose ADD 93.40 in Point2Pose's run, 88.9 in 2610.11815's; BundleSDF reruns range 87.4 to 92.6.

| # | method | ADD-S / ADD (CD) | against | source |
| --- | --- | --- | --- | --- |
| 1 | FoundationPose (CAD) | 97.16 / 93.40 | render of the mesh | Point2Pose Table 1 |
| 2 | BundleSDF | 96.52 / 92.62 (0.57) | t-1 and keyframes, then the SDF | its table |
| 3 | Compact pose graph (2610.11815) | 96.4 / 92.2 | t-1 and keyframes | its Table 1 |
| 4 | 6DOPE-GS | 95.07 / 84.33 (0.41) | keyframes, then Gaussians | its Table 2 |
| 5 | Point2Pose | 94.63 / 80.79 (1.02) | point tracks, online TSDF | its Table 1 |

YCB-Video tracking, RGB-D (ADD-S / ADD): 2610.11815 (model-free) 98.2 / 96.5 (own length); FoundationPose 97.9 / 96.0; 2607.23468 98.1 / 95.0; ICG+ 97.9 / 94.3; BundleSDF rerun 97.6 / 93.8; se(3)-TrackNet 95.7 / 93.0 (FP Table 4, 2607.23468 Table II, 2610.11815 Table 1). RGB only: GoTrack 69.3 ADD (2506.07155), FoundationPose not listed.

HOT3D tracking: only GRC-Pose (2609.39116, own protocol, RGB, generated mesh) compares, AR GRC-Pose 34.0, Dynhor 31.9, GigaPose 31.4, FoundationPose 3.4; FoundationPose's 3.4 next to its 88.7 on YCBInEOAT in the same paper looks like a setup failure.

BOP Classic-Core, unseen objects, 6D localization (AR_Core, 92 rows, read 15 Dec 2026 from bop.felk.cvut.cz/leaderboards/pose-estimation-unseen-bop23/bop-classic-core/). All top 9 are RGB-D.

| row | entry | AR_Core | s / image | what it does |
| --- | --- | --- | --- | --- |
| 1 | SHARP-test (2026-11) | 0.871 | 3.5 | no description, no paper |
| 2 | CIPE-6D++ (2026-12) | 0.854 | 35.8 | detections pooled, WAPR's 24 starts, then FoundationPose refiner and scorer |
| 4 | WAPR.v2 (ECCV 2026) | 0.845 | 50.8 | its own wide-angle render-and-compare refiner, FoundationPose scorer |
| 5 to 8 | FRTPose-WAPR | 0.834 to 0.844 | 117 to 230 | WAPR plus FoundationPose refiner |
| 9 | FreeZeV2.2 | 0.833 | 21.7 | DINOv2 plus GeDi features matched to the model, RANSAC, ICP; no render |
| 10 | SRTP-FoundationPose | 0.829 | 125.8 | FoundationPose weights, 252 starts, more detections |
| 30 | FoundationPose (NVIDIA, 2024-08) | 0.734 | 29.3 | render and compare |

Best RGB-only: Co-op 0.682 (templates, then a render-to-image flow refiner). Seen objects (143 rows): HACKPose 0.877 (0.18 s, no paper), Flose 0.865 (2602.19719, flow matching), SCFlow 0.860, GPose2023 0.856; HccePose plus FoundationPose refiner 0.847.

BOP-H3 (HOT3D, HOPEv2, HANDAL), unseen 6D detection, AP_H3. Model-based: 3PT-Pose 0.587 (multi-view RGB, no paper), 3PT-Pose-H3 0.586 (CAD-prompted transformer with templates, then a multi-view correspondence refiner), Co-op 0.464, GigaPose plus GenFlow 0.312. Model-free: X0 0.508 (no paper), NovaSplat 0.495 (3DGS render and compare), GFreeDet2 0.466 (3DGS templates, GoTrack refiner). No FoundationPose entry with an H3 average; SAM 3 plus FoundationPose on HOPEv2 alone is 0.668, the best HOPEv2 number there.

What this says about FoundationPose:
- Single image (BOP): plain FoundationPose is row 30 of 92, 0.137 below the top; the user is right. But rows 2 to 8 and 10 still run FoundationPose's refiner or scorer inside; WAPR is the one with its own refiner, FreeZeV2 the best with no render.
- Video tracking on the sets 2026 papers use: FoundationPose is first or within 0.5 ADD of first on YCBInEOAT and YCB-Video, and first in one of two HO3D runs. The near-ties are a keyframe tracker with no network (2607.23468) and a model-free keyframe pose graph (2610.11815). It falls clearly behind only under fast motion (RoPT) and on HOT3D in one paper's own setup.
- The common sets are near saturation (ADD-S 96 to 98), so they cannot separate the leaders.

### Wider: every family that tracks things in 3D over video (15 Dec 2026)

2026 papers per benchmark, counted from their evaluation tables by four search agents (searches.md, "Search: 3D tracking benchmarks of every family, 2026"). Counts are lower bounds, roughly plus or minus 3; "conf." is papers with a 2026 venue seen (most ids after 2606 have none yet).

| family | benchmark | 2026 papers (conf. / total) | metric | output |
| --- | --- | --- | --- | --- |
| 3D point tracking and 4D with tracks (about 50 papers) | TAPVid-3D (ADT, DriveTrack, PStudio) | 8 / 24 | AJ, APD, OA | points |
| | WorldTrack (ADT, Dynamic Replica, PointOdyssey, PStudio) | 5 / 15 | APD, EPE | points, world frame |
| | PointOdyssey, Dynamic Replica, other protocols (long video, L-16 / L-50) | 5 / 14 | APD, EPE | points |
| | Kubric / CVO | 3 / 7 | APD, EPE | points |
| | DyCheck iPhone | 2 / 5 | PCK, EPE, AJ | points, per-video fits |
| | HOT3D, HO3D, DexYCB, ARCTIC | 0 / 3 | APD | points |
| | NVIDIA Dynamic, TAPVid-MV, LSFOdyssey | 1 / 2, 1 / 2, 0 / 1 | | |
| 3D multi-object tracking (21 papers) | nuScenes tracking | 3 / 8 | AMOTA | boxes with yaw |
| | KITTI tracking | 3 / 4 | HOTA | boxes with yaw |
| | Occ3D 4D panoptic occupancy (nuScenes, Waymo) | 2 / 3 | STQ | voxel ids |
| | Waymo, AI City, V2X-Seq, JRDB, TruckScenes | 0 to 2 each | | boxes |
| | SemanticKITTI 4D panoptic, Argoverse 2, indoor (ScanNet, SUN RGB-D) | 0 found | | |
| 3D single-object tracking, lidar | KITTI SOT, nuScenes SOT | 1 / 6, 3 / 6 | Success, Precision | box |
| Scene flow (about 16 papers) | Argoverse 2 (2026 challenge) | 1 / 6 | dynamic normalized EPE | per-point flow, 2 to 5 frames |
| | nuScenes, KITTI, Waymo, FlyingThings3D | 3 / 5, 1 / 5, 1 / 4, 0 / 4 | EPE | per-point flow |
| Object 6D pose tracking (above) | YCBInEOAT, HO3D, YCB-Video | 0 / 6, 0 / 4, 0 / 4 of 15 tracking papers | ADD, ADD-S AUC | 6D pose |
| Hand-object | HOT3D, ARCTIC, HO3D, DexYCB | 0 / 5 each | hand pose mostly | 1 of 5 tracks the object |
| Category-level pose | REAL275, HouseCat6D | 0 / 6 each | IoU, 5 deg 2 cm | single image; no 2026 tracking paper found |

Only object pose tracking follows an object as a whole in 6D: 3D MOT and SOT output a box with yaw only (no roll, no pitch), and none track by their points. Point tracking and 4D are the largest family by count.

Leaders on the used benchmarks beyond those above (each method's own or one paper's table; protocols do not mix):

- TAPVid-3D: see "Numbers to beat" (SparTrack3D 38.1 APD full split; ARROW 34.1 minival). One more table, 2612.04828 Table 1 (minival, true intrinsics), AJ / APD: CoTracker3 + MegaSaM + refiner 23.7 / 33.1, SpatialTrackerV2 + refiner 20.9 / 32.3, OmniX 19.7 / 28.0, TrackEverything 18.7 / 27.2, 4RC 18.2 / 26.0.
- Video depth, 4D models next to 3D models, ARROW tab/video_depth.tex (2610.01314, per-sequence scale only), AbsRel Bonn / KITTI / 7-Scenes: ARROW 0.041 / 0.036 / 0.213, pi3 0.042 / 0.037 / 0.219, DA3 0.042 / 0.051 / 0.209, SM4RT 0.051 / 0.037 / 0.211, 4RC 0.043 / 0.053 / 0.204, V-DPM 0.049 / 0.068 / 0.210, Any4D 0.052 / 0.066 / 0.229, VGGT 0.053 / 0.056 / 0.212, VGGT-Omega 0.115 / 0.038 / 0.210. 4RC Table 3 (2602.10094, per-sequence scale), Bonn / Sintel: 4RC 0.051 / 0.311, pi3 0.050 / 0.246, VGGT 0.055 / 0.297. No paper found scoring 4D and 3D models on moving pixels apart.
- WorldTrack, ARROW Table 1 (2610.01314), APD on ADT / DR / PO / PStudio: ARROW 93.6 / 88.0 / 85.3 / 85.8 (query decoder over a video latent), UniQuery4R 87.2 / 79.3 / 83.8 / 84.8, SM4RT 86.9 / 82.8 / 81.1 / 78.8 (global point map plus motion field), OmniX 91.1 / 79.9 / 78.7 / 77.2, 4RC 83.2 / 84.4 / 83.2 / 68.2; SpatialTrackerV2 91.8 on ADT, 67 to 73 elsewhere. Fix4D Table 1 (2611.41273, 48 frames), average APD: 4RC + Fix4D 84.8, V-DPM 82.8, STv2 + Fix4D 81.8, 4RC 81.5, STv2 80.3, Point4D 79.0, TAPIP3D 76.9, D4RT 76.5.
- PointOdyssey / Dynamic Replica / PStudio long video, Point4D Table 1 (2609.09145), APD: SpatialTrackerV2 0.611 / 0.772 / 0.719, Point4D 0.585 / 0.856 / 0.731, 4RC 0.559 / 0.733 / 0.613, V-DPM 0.559 / 0.666 / 0.719, TAPIP3D 0.417 / 0.806 / 0.741. Track4World Table 2 (2603.02573, ECCV 2026), world frame APD L-16: Track4World 0.564, V-DPM 0.514, Any4D 0.504.
- Kubric dense (Track4D Table 5, Sim(3)), APD all: Track4D 0.336, TraceAnything 0.288, Any4D 0.224, V-DPM 0.173. DyCheck tracking (DynMF2 Table 1, per-video fits), PCK: DynMF2 53.2, MoSca 51.2, Shape of Motion 47.0.
- nuScenes tracking test leaderboard (nuscenes.org, read 15 Dec 2026), AMOTA. All: NEMOT 0.779, OptiPMB 0.767, Fusion-Poly 0.765 (2603.08199, the only 2026 entry in the top 5), DINO-MOT 0.763, MCTrack 0.763. Lidar only: NEMOT 0.756, NEBP-V3 0.746. Camera only: DualViewDistill 0.669, LiAuto-Track 0.663, StreamPETR-Large 0.653. Each frame's detections are matched to tracks predicted by a motion model (Kalman, Poisson multi-Bernoulli, belief propagation), or carried as track queries.
- KITTI tracking leaderboard (cvlibs.net, car), HOTA: udeer-trackgla 85.43, SCCTrack 84.11, BindTrack 83.62, PB-MOT++ 83.16, Offline-Poly 83.00.
- Argoverse 2 scene flow, 2026 challenge board, mean dynamic normalized EPE over 5 sets (lower is better): SynFlow-4k with real data 0.220, UniFlow-DeltaFlow 0.242, SynFlow-4k unsupervised 0.257, UniFlow-Flow4D 0.264, DeltaFlow 0.269. All take a 5-frame window and output one flow step.
- KITTI SOT, Success / Precision: ChronoTrack 71.8 / 90.1 (long memory), P2P-voxel 71.7 / 89.4, CompTrack 71.4 / 89.3. nuScenes SOT: TrajTrack 62.25 / 75.15, FocusTrack 61.72 / 74.35, CompTrack 61.04 / 73.68.
- 3D MOT leaders on jumps (read 20 Dec 2026): nuScenes 3D MOT leaders, how they handle jumps (CenterPoint 2006.11275, Fast-Poly 2403.13443, MCTrack 2409.16149, OptiPMB 2503.12968, Fusion-Poly 2603.08199, DualViewDistill 2510.10287) ; arXiv ids as listed ; lidar trackers back-project or predict by detector velocity, gate by class distance or GIoU, two or three stage matching; camera ones propagate instances by velocity ; centerpoint/, ab3dmot/, simpletrack/, polymot/, fastpoly/, mctrack/, optipmb/, fusionpoly/, dualviewdistill/ summary.md

### Point trackers against pose trackers on rigid objects

No paper runs a 2026 point tracker (SparTrack3D, TrackEverything, ARROW, Aion) or TAPIP3D as an object pose tracker, and no one has scored both kinds on ADT, HOT3D or Kubric, which carry both truths. What exists:

- ProxyPose (2607.06555, preprint; proxypose/summary.md) runs SpatialTrackerV2 and CoTracker 3 + DA3 depth, with a Kabsch fit per object, next to FoundationPose (CAD and true depth) and BundleSDF on HO3D and YCBInEOAT. ADD / ADD-S %, poses relative to frame 1: HO3D FoundationPose 72.5 / 88.7, BundleSDF 75.2 / 89.4, SpatialTrackerV2 71.6 / 89.0, CoTracker 3 67.5 / 85.7; YCBInEOAT FoundationPose 64.1 / 80.8, SpatialTrackerV2 59.7 / 81.0, CoTracker 3 63.5 / 78.5. Level on ADD-S, behind on rotation (ARE 15 deg FoundationPose, 22 to 24 deg SpatialTrackerV2). The point trackers get estimated depth and no mesh. ProxyPose itself (video diffusion, RGB only) beats all: 82.5 / 91.7 on HO3D.
- Point2Pose (2604.10415, ECCV 2026), a pose tracker built on 2D point tracks: behind FoundationPose with CAD on HO3D (94.6 against 97.2 ADD-S) and YCBInEOAT, far ahead with several objects and full hiding (own YCBMultiTrack-Real 89.4 against 42.5).
- SPOT (2411.00965, robot imitation): CoTracker + RANSAC poses against FoundationPose; FoundationPose wins precision tasks, ties simple ones (bar chart only).
- Real2Sem2Real (2610.28880): FoundationPose with estimated depth falls to 30.3 / 22.8 ADD-S / ADD on YCBInEOAT (3.0 / 1.5 with raw monocular depth), against 95.8 / 93.5 with true depth.

What the papers say, then: with a mesh and true depth, render-and-compare is equal or better, mostly on rotation; point tracks win when objects are fully hidden and come back; FoundationPose collapses with estimated depth, while point trackers were run with it. Textureless and shiny objects have no numbers on either side.

## Video to a physics world (real to sim)

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| AHa-3D | 2026-12 | coding-agent real to sim from a photo or video into Blender; Pi3X points, SAM 3 masks; room shell as a RANSAC plane per wall, floor and ceiling joined at corners; no engine | arXiv; TeX | pipeline, no | 2612.15487, aha3d/ |
| 4DCodeArena | 2026-12 | benchmark, 158 tasks: agents rebuild an image or video prefix as a Blender scene and continue it; contact-rich physics hardest for all | arXiv; abstract only | no | 2612.22564 |
| GeoReact | 2026-12 | a video model (Cosmos) taught to react to static geometry from 6.3K paired PyBullet and Blender clips varying one stationary thing (ramp angle, barrier, channel width); paired response error down 16.7% to 54.2% over each backbone | arXiv; TeX | maybe a forecasting test later | 2612.20925, georeact/ |
| StreamST-WM | 2026-12 | object-centric JEPA world model: each object a pixel-aligned tube summarised to one token, a predictor forecasts all steps at once; SAM 2 masks for training | arXiv; abstract only | no, 2D planning | 2612.20875 |
| Harness4D | 2026-12 | agent turns one RGB video into a Blender scene; objects only with V-HACD colliders, no static scene; MuJoCo static survival 1/20 to 4-5/20 | arXiv; TeX | pipeline, no | 2612.08678, harness4d/ |
| LaGSplat | 2026-08 | one object's dynamics as a learned Lagrangian over a few latent coordinates, from video | arXiv; abstract only | one object, fitted | 2608.16324 |
| Agentic Real2Sim | 2026-07 | VLM agents chain segmentation, image-to-3D and FoundationPose tracking into a simulatable twin; static scene only a ground plane under a VLM-picked object, background a splat render without collision | arXiv; TeX | whole scene to sim as a pipeline | 2607.19190, agentic_real2sim/ |
| VidAct, ObjectForesight, Do as I Do, SimToolReal, From Pixel to Poses | 2025-26 | video to object 6-DoF paths for robots or sim, all on the same chain (segmenter, image-to-3D, FoundationPose-style tracker) | arXiv | named only, same chain as OVOW | not read |
| Physics-constrained Real2Sim | 2026-02 | differentiable rigid-body simulation refines tracked poses, mass and friction | RA-L 2026 | fitting through an engine | 2602.12633 |
| PhysVerse | 2026-12 | video to physics of one soft object | not read | no | 2612.04049 |
| Awesome-Real2Sim | 2026-11 | list of real-to-sim work | Real2SimLab | nearest survey | 2611.34849 |
| DeXplicit | 2026-10 | 3D object motion first, then rendering | arXiv | idea | 2610.30781 |
| Physical Registry | 2026-10 | explicit state inside a video model | arXiv | idea | 2610.16365 |
| Tracking Is Not Permanence | 2026-10 | Cosmos loses an object carried in a container | arXiv | for an explicit world | 2610.07355 |
| 4Director | 2026-10 | given poses steer a video generator | not read | no | 2610.02160 |
| FIRE3D, TriSplat | 2026 | images to simulation-ready scenes | not read | no, not video | 2609.08848, 2605.26115 |
| Neural Voxel Dynamics | 2026-06 | bouncing primitives, fixed cameras | not read | no | 2606.26410 |
| WRBench | 2026-06 | 23 video models; things come back in their old state | arXiv | for an explicit world | 2606.20545 |
| Δynamics | 2026-05 | a VLM writes the scene for an engine; 400K MuJoCo scenes | CVPR 2026 | CLEVRER only | 2605.20576 |
| MatPhys, ReconPhys, EgoPhys | 2026 | video to physics of one soft object | not read | no | 2605.19386, 2604.07882 |
| MonoPhysics | 2026 | per-scene differentiable engine | not read | per scene | - |
| V-JEPA 2 | 2025 | learned containment after 3,000 synthetic steps; V-JEPA 2-AC trains its predictor with teacher forcing over 15 steps plus a 2-step rollout loss | Meta | against an explicit world | 2506.09985, vjepa2/ |
| CHASER | 2026-12 | metric scale from a human body prior (W-MPJPE 149.2 against 208.8 with learned scale); scene stays a point map with collision energies | arXiv; TeX | for scale, not static geometry | 2612.23448, chaser/ |
| GravHMR | 2026-11 | world frame from GeoCalib on 1 in 5 frames carried through ViPE rotations; EMDB-2 WA100 with GeoCalib vertical 62.8 against true gravity 63.5 | arXiv; TeX | how gravity is found from video | 2611.29614, gravhmr/ |
| EgoMo3R | 2026-11 | egocentric: ground plane and gravity from a human motion prior; static and moving points split by MAD filtering of residuals | arXiv; TeX, skimmed | needs a person | 2611.01627, egomo3r/ |
| Support2Sim | 2026-11 | one image to PyBullet (240 Hz): DA3 depth, RANSAC ground plane sets up, V-HACD objects, FoundationPose plus a support graph, then settling | arXiv; project page | one image | 2611.32727, support2sim/ |
| GRASE | 2026-10 | multi-view: planar architectural shell by RANSAC planes plus a joint least-squares refit; furniture as primitives | arXiv; TeX, skimmed | several views | 2610.21498, grase/ |
| ORD-WM | 2026-10 | object-token world model from RGB-D; fixed support surfaces are one SDF latent token each with a role embedding, never updated; no ablation of them | arXiv; TeX | how a learned model takes in the static scene | 2610.23156, ord_wm/ |
| CalibAnyView | 2026-05 | intrinsics and gravity from one or a few views; VGGT-initialised; ray angle error 1.0-1.4 deg against GeoCalib 4.0-4.6 on ScanNet++ (2-8 views); gravity error not extracted | arXiv; TeX, skimmed | gravity candidate | 2605.14615, calibanyview/ |
| CRISP | 2025-12 | monocular video with a person to Isaac Gym: the scene as about 50 convex planar cuboids (normal clustering, RANSAC, 0.05 m thick), hidden supports completed from contact; planes beat TSDF and NKSR meshes: sim success 93.1% vs 75.9% / 79.3%, 23K vs 15K / 16K FPS (main table) | ICLR 2026; code | the measured case for planes as static colliders | 2512.14696, crisp/ |
| GWM | 2025-08 | Gaussian world model for mobile manipulation; no explicit static collision structure | arXiv; TeX | no | 2508.17600, gwm/ |
| VideoMimic | 2025-05 | phone video to humanoid policy and terrain: MegaSaM, GeoCalib gravity on frame 1, NKSR mesh with top-down hole fill (60 s per 300 frames), 11x11 heightmap; moving points leaking in is the named failure | arXiv; code | the dense-mesh baseline | 2505.03729, videomimic/ |
| WonderPlay | 2025-05 | one image; background a static Gaussian surfel set acting as a fixed boundary in a shape-matching rigid solver | arXiv; TeX | one image | 2505.18151, wonderplay/ |
| Real-is-Sim | 2025-04 | Warp rigid sim at 60 Hz synced to a robot; ground set by hand, objects spheres | arXiv; TeX | no | 2504.03597, real_is_sim/ |
| PhysGen3D | 2025-03 | one image to MPM; background collider from DUSt3R depth smoothed by bilateral normal integration; objects sinking into the ground a named failure | arXiv; TeX | one image | 2503.20746, physgen3d/ |
| Vid2Sim | 2025-01 | hand-held urban video to Unity: Gaussians for looks, a TSDF mesh exported from them as invisible collider; navigation success 81-82% vs 48.8% mesh-only | arXiv; TeX | dense mesh from Gaussians | 2501.06693, vid2sim/ |
| DreMa | 2024-12 | robot world model of Gaussians plus meshes; table a RANSAC plane made a fixed convex hull in PyBullet | arXiv; TeX | no learned dynamics | 2412.14957, drema/ |
| Video2Game | 2024-04 | video to a web game: NeRF baked to a mesh by marching cubes, entities cut out, background colliders as convex polygons, PyBullet | arXiv; code | the original video-to-game | 2404.09833, video2game/ |

Static scene for physics, what the papers say (20 Dec 2026): engines get either a few planes or cuboids (CRISP, AHa-3D, GRASE, Support2Sim, DreMa) or one fused mesh (VideoMimic NKSR, Vid2Sim TSDF, Video2Game marching cubes, PhysGen3D). Only CRISP measures the choice: planes beat TSDF and NKSR meshes on simulation success and speed. Gravity comes from GeoCalib (VideoMimic, GravHMR) or a fitted ground-plane normal (Support2Sim). The split from moving things is masks of the mover plus filtering; leaks of moving points into the static mesh are the named failure. Learned simulators (FIGNet, SDF-Sim, RiCo, RigidFormer, ORD-WM) take the static scene as kinematic mesh faces, one more SDF object, a ground plane or a fixed token; none was found trained on static geometry rebuilt from video, and none ablates it. NeRD keeps the engine's collision detection and learns only the solver.

### Drawing a scene the way a modeller does: primitives, programs, agents in Blender (26 Dec 2026)

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| CodingDINO | 2026-11 | writes Blender programs, looks, writes again; likeness .450 to .887 only after reward; chamfer no better | arXiv; main text; code Apache-2.0 | how to teach the loop | 2611.40817, codingdino/ |
| BlenderFORGE | 2026-11 | small model moves things in Blender to match a picture; 1.5 to 36.0 at .5 | NeurIPS 2026; main text; code MIT | lessons by disturbing finished scenes | 2611.10768, blenderforge/ |
| Tree Diffusion | 2024-05 | looks at its own drawing and list, says one edit; taught by spoiling true lists, no play, one GPU, 2D | NeurIPS 2024; main text | the nearest recipe with known truth | 2405.20519, tree_diffusion/ |
| SOV-CAD | 2026-07 | pictures to CAD steps, looks after every step, one GPU, no play | arXiv; read | kind plus amounts in 256 steps | 2607.04119, sov_cad/ |
| TVRBench | 2026-06 | flies to match a photo and says stop; shown 53.0, then play 77.0 | arXiv; read | last 3 looks as memory, stop as a move | 2606.01247, tvrbench/ |
| ViewSuite | 2026-05 | flies to a hidden view; play alone 3.2, shortest paths from own play 47.8 | arXiv; read | play from nothing fails | 2605.29563, viewsuite/ |
| CriticHack | 2026-10 | a learnt grader as reward: right +10.2, wrong +10.9 points | arXiv; read | never the grader as reward | 2610.02527, critichack/ |
| Procedural facades | 2026-11 | facade photo to split and repeat rules, with 2 look-and-fix rounds | arXiv; main text; no code | nearest learnt loop on buildings | 2611.03143, facade_procedural/ |
| L2D2-GS | 2026-06 | learns where to add Gaussians from the drop in picture error | arXiv; main text; no code | how to teach adding without true shapes | 2606.29374, l2d2_gs/ |
| SEIG | 2026-06 | untrained agent, blockout then detail, a checker per stage | arXiv; main text; no code | the stages | 2606.02580, seig/ |
| BoxSplitGen | 2026-02 | splits one box step by step; no picture in | arXiv; main text; no code | how to teach splitting | 2602.20666, boxsplitgen/ |
| Editing visual programs | 2024-06 | one local edit at a time, worked out on its own drafts | NeurIPS 2024; main text; code | how to teach add and drop | 2406.02383, edit_programs/ |
| Prim-Agent | 2020-03 | drags and deletes boxes, then edge loops | ECCV 2020; main text | the first of this kind, low scores | 2003.12397, prim_agent/ |
| SuperArt | 2026-12 | shapes shared over an object's states, with screw motion for its joints; points in | arXiv; TeX in part; no code | idea only | 2612.10413 |
| Compact CSG (DASH) | 2026-12 | adds and cuts shapes; IoU 0.9111 on V-HACD; a fit, not learned | arXiv; TeX in part | single clean meshes | 2612.10607 |
| SuperStream | 2026-12 | each object as up to 16 bendable superquadrics, updated per frame; ADT IoU 0.420 with true depth and cameras; trained to copy the shapes a teacher gives on the whole object | arXiv; TeX read; base code out | maybe | 2612.34795, superstream/ |
| Dr.Agent | 2026-12 | agents write shape programs, a differentiable renderer fits the numbers; 4.18 cm on one office; 8 to 12 h a scene | arXiv; TeX in part; no code | idea only | 2612.14084, dr_agent/ |
| SimNet++ | 2026-12 | rooms to part programs with mass and joints, runs in MuJoCo; scene chamfer 4.07 cm from DA3 depth | arXiv; TeX in part; code soon | watch | 2612.13621, simnetpp/ |
| SuperDyn | 2026-11 | why learned superquadrics miss thin parts; recall 0.44 to 0.90 | arXiv; TeX in part; no code | read before using superquadrics | 2611.39972, superdyn/ |
| SceneAnything | 2026-11 | outdoor and indoor video to Blender with moving rigid things; USD 18 to 111 a scene; judged by looks | arXiv; TeX in part; no code | watch | 2611.25340, sceneanything/ |
| MAVE | 2026-11 | film shot to a blockout of boxes and cylinders in 6 to 15 min for under USD 0.5 | arXiv; TeX in part; code MIT | quickest agent to try | 2611.22464, mave/ |
| SceneWright | 2026-11 | benchmark, 50 synthetic outdoor scenes for coding agents; best 0.654 overall, geometry of the best tier 0.44 to 0.54 | arXiv; TeX in part | agents alone are weak on metric shape | 2611.40692 |
| I2CD | 2026-10 | learned: one picture to up to 12 solid convex pieces that load in MuJoCo, 0.51 s; IoU 65.7% | arXiv; TeX in part; code promised | watch | 2610.03453, i2cd/ |
| Superquadric inlier refinement | 2026-09 | RANSAC fit of superquadrics, not learned | arXiv; abstract; code | skip | 2609.35725 |
| SuperFlex | 2026-07 | learned: object points to up to 16 bendable superquadrics in 0.008 s; IoU 0.72 with 5.6 shapes, 0.87 after a 5 s fit; trained on inside and outside | ECCV 2026; TeX in part; code and weights | best learned one with code; its loss is the reference | 2607.01015, superflex/ |
| Prompting primitives | 2026-07 | no training: a VLM names the parts, then a fit; measures SuperFlex at 63 to 68% IoU | arXiv; TeX in part | outside check of SuperFlex | 2607.05568 |
| Superquadric diffusion | 2026-06 | makes up new shapes from superquadrics | ICML 2026; abstract | not from input | 2606.08957 |
| Fine-to-Coarse Cuboid | 2026-05 | learned: 128 cuboids forced down to 7 during training, with a volume loss; IoU 51.9% on ShapeNet | Eurographics 2026; code and weights, research only | how to prune by schedule; one network per class | fine_to_coarse_cuboid/ |
| LiP-Map | 2026-02 | planes with edges tied to 2D lines, fitted per scene in 6 to 8 min; line F-score 0.443 to 0.474 against LIMAP 0.114 to 0.216 | arXiv; TeX in part; code, no licence | quickest fit to try | 2602.01296, lipmap/ |
| XD-MAP | 2026-01 | street poles as cylinders and signs as planes, one fit per object over the drive from laser points and masks | CVPR workshop; TeX in part; no code | closest to our wobbly pole | 2601.14477, xd_map/ |
| SuperFit | 2025-12 | one 8-number primitive for cylinders, cones, bent and tapered bars; IoU 88.7 with 24 shapes; boxes only 82.3, superquadrics 76.5 at about 20 | arXiv; TeX in part; code out | which shape is enough; clean single meshes | 2512.09201, superfit/ |
| MeshCoder | 2025-08 | object point cloud to Blender Python; IoU 86.23 on lamps | arXiv; tables only; code MIT | single objects | 2508.14879 |
| Fast SceneScript | 2025-12 | SceneScript decoding about 5 times faster, same accuracy | arXiv; TeX in part | rooms, points in | 2512.05597, scenescript/ |
| Δynamics | 2026-05 | 10 frames to a MuJoCo file of up to 6 spheres, cylinders and boxes; real clips mask IoU 0.26 as it comes, 0.65 after fitting | CVPR 2026; TeX in part; no code on 26 Dec 2026 | nearest to video in, playable shapes out; table tops | 2605.20576, delta_dynamics/ |
| SuperDec | 2025-04 | learned: object points to up to 16 superquadrics, surface distance only; IoU 0.59 with 5.8 shapes | ICCV 2025; TeX in part; code and weights | what SuperFlex builds on; simplest loss to read | 2504.00992, superdec/ |
| PrimitiveAnything | 2025-05 | whole object's points to boxes, cylinders, ellipsoids; learned from 120K objects split by hand, 30.9 shapes each | SIGGRAPH 2025; TeX in part; code, weights, test set GPL-3.0 | single objects; far less exact than fitting | 2505.04622, primitive_anything/ |
| Light-SQ | 2025-09 | superquadrics fitted to clean meshes, IoU 0.861 with 61 | arXiv; tables only; no code (SuperFit says) | single objects | 2509.24986 |
| PrITTI | 2025-06 | makes up streets as boxes and ellipsoids; DETR-style slots per class on KITTI-360 | arXiv; TeX in part | the decoder and loss, not from video | 2506.19117, kitti360/ |
| SceneScript | 2024-03 | room as wall, door, window and box commands; from pictures only, F1 0.661 at 5 cm, with points 0.903 | ECCV 2024; TeX in part; points version's weights CC BY-NC | the scoring recipe; rooms only | 2403.13064, scenescript/ |
| SpatialLM | 2025-06 | room point cloud to walls, doors and boxes as text; code and weights | NeurIPS 2025; TeX in part | rooms only | 2506.07491, spatiallm/ |

### A whole scene as shapes in one pass, with no notion of an object (27 Dec 2026)

No work found does all of it. PLANA3R, SuperDec, SuperFlex, Pixel-wise Planarity and Δynamics are in the other sections.

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| On-Demand 4DGS | 2026-12 | Gaussians asked for at any point and time, on top of a frozen D4RT; PSNR 30.5 over eight benchmarks against 18.7 to 24.5 | arXiv; TeX in part | Gaussians, no shapes | 2612.32778 |
| PointSplatV2, GoForward, USTAG | 2026-12 | moving Gaussians in one pass (queries; per pixel, driving; driving) | abstracts only | no | 2612.11717, 2612.38685, 2612.09495 |
| ProxyVerse-15K | 2026-11 | street, walk and home video to typed boxes with motion; 112 h and a one-pass baseline copying the labels; walking vehicle F1 0.404, building IoU 0.154 | arXiv; TeX read | nearest in and out; objects of known classes, not shapes | 2611.36315, proxyverse/ |
| GeoGSplat | 2026-10 | Gaussians placed from 3D anchors beat free placing | abstract only | supports anchors | 2610.36760 |
| LocusGS | 2026-08 | each query has a 3D place, refined per layer; PSNR 24.80, free queries 23.44, per pixel 23.12 | arXiv; TeX read | the direct test of where a query comes from | 2608.12825, locusgs/ |
| FLM-Occ | 2026-06 | room picture to 32 superquadrics, no objects; IoU 65.3; likelihood of occupied voxels | ECCV 2026; TeX read | nearest for solid shapes; still, rooms | 2606.21373, flm_occ/ |
| C4G, C3G | 2026-05, 2025-12 | about 2K Gaussians from free queries, no cameras needed; C4G taught also by a depth and a track model | arXiv; TeX in part | no unseen-data score | 2605.31595, 2512.04021 |
| TokenGS | 2026-04 | free queries to Gaussians; each query keeps to one place in space over scenes | arXiv; TeX read | with LocusGS | 2604.15239, locusgs/ |
| UniQueR, SparseGen | 2026-03, 2026-04 | sparse 3D queries to Gaussians, hidden parts filled | TeX in part; abstract only | no | 2603.22851, 2604.13905 |
| QuadricFormer | 2025-06 | six street cameras, one moment, to 1,600 superquadrics from learnt places, moved over 4 layers; 0.5 m voxels, IoU 31.2 against 31.5 for plain voxels | NeurIPS 2025; TeX and code read | how a street set is refined; far too coarse, still, needs true voxels | 2506.10977, quadricformer/ |
| SuperOcc, SuperQuadricOcc | 2025-11 to 2026-01 | street cameras to superquadrics, scored in coarse voxels | abstracts only | not read | 2601.15644, 2511.17361 |
| 4D Primitive-Mache | 2025-12 | rigid pieces from video, joined by motion afterwards | arXiv; TeX in part | shapes first, group later; a fit per video | 2512.16564, primitive_mache/ |
| MoVieS | 2025-07 | a moving Gaussian per pixel, taught with true 3D motion | arXiv; TeX in part | no grouping | 2507.10065 |
| STORM | 2025-01 | a Gaussian per pixel, velocity mixed from 16 motion tokens, groups come out by themselves; flow error 0.276 m | ICLR 2025; TeX read | grouping by motion, learnt in one pass; driving, no turning | 2501.00602, storm/ |
| SLARM, DynamicVGGT | 2026-03 | follow STORM | abstracts only | no | 2603.22893, 2603.08254 |
| Robust Shape Fitting | 2024-03 | one room picture to cuboids with no cuboid labels, fitted on predicted depth | abstract only | rooms | 2403.10452 |
| Compositional 3D structure | 2020-12 | parts read locally carry from chairs to tables (error 0.054), wholes do not (0.091) | TeX read | parts carry over if read locally | 2012.02493, part_generalize/ |
| Learning to Group | 2020-02 | small pieces merged by a local rule; 38.9 on unseen kinds against 31.2 with the whole object in view | ICLR 2020; TeX read | same lesson | 2002.06478, learning_to_group/ |

## Depth and camera

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| Jojo4D | 2026-11 | 4D from two or more cameras | not read | no | 2611.37946 |
| Depth Pro 2 | 2026-11 | windowed metric video depth, no camera; S 24M, B 97M, L 334M, H+ 872M (Table 1), focal model 23.5M; B200 32 frames VGA 347 / 270 / 150 / 96 FPS (Table 13) | Apple; weights public, research-only licence | our depth | 2611.26603, depth_pro_2/ |
| SpatialArena | 2026-11 | 52 models compared; scale drifts on long walks | arXiv | the benchmark study | 2611.32816, spatial_arena/ |
| ATE gaming | 2026-11 | a straight line games ATE | arXiv | check RPE too | 2611.00482 |
| Surveys | 2026 | feed-forward scene modelling, 4D reconstruction | arXiv | no video depth | 2604.14025, 2609.39960 |
| VGGT-Omega | 2026-05 | best camera and depth up to scale; trained at 0.2B to 10B, only 1B released; 25 frames at 624x416 7.8 GB peak on A100 (README) | CVPR 2026 oral; gated weights, FAIR non-commercial research licence | best up to scale; 26 GB | 2605.15195, vggt_omega/ |
| WildPose | 2026-05 | bundle adjustment with a MoGe-2 prior, poses only | Apache code | candidate | 2605.12774, wildpose/ |
| GemDepth | 2026-05 | video depth, 32-frame windows on DINOv2: predicted camera poses embedded into features plus cross-frame attention, no flow; Table 1 AbsRel Sintel 0.157, Bonn 0.051, KITTI 0.071 vs Video Depth Anything 0.295, 0.071, 0.083 (affine fit) | arXiv, page summary | best relative video depth found | 2605.10525 |
| DyFN | 2026-05 | holds scale frame to frame on MoGe | CC BY 4.0 | small module | 2605.25308, dyfn/ |
| MetricTrail, LoGeR | 2026 | long-walk depth | not read | metre-scale drift, no | - |
| Pi4 | 2026-11 | depth, camera, metric scale, 2D/3D tracks and moving masks in one pass; geometry model 343M (DINOv3), motion branch trained on frozen geometry, about 0.5B total; Table 2 video depth (sequence scale and shift) AbsRel Sintel / Bonn / KITTI 0.160 / 0.043 / 0.036 vs Pi3X 0.189 / 0.038 / 0.034, Pi3 0.211 / 0.044 / 0.037, VGGT-Omega 0.201 / 0.117 / 0.049, DA3-Giant 1.1 0.210 / 0.048 / 0.053; Sintel ATE 0.032 vs Pi3 0.073, VGGT-Omega 0.092; 25 frames at 512x288 4.1 GiB, 4.1 s with tracking (repo docs) | weights public, CC BY-NC 4.0 | best and smallest of the big multi-frame models | 2611.23144, yyfz/Pi4, pi4/ |
| VGGT-mu | 2026-11 | 120M camera-only VGGT; 500 frames 5.3 GiB vs VGGT-Omega 41.8 (Table 1) | code and weights linked, licence not stated | no depth | 2611.36151 |
| Depth Anything 3 | 2025-11 | depth and camera, any number of views; Small 0.08B, Base 0.12B (Apache 2.0), Large 0.35B, Giant 1.15B (CC BY-NC 4.0); Table 8 A100 504x336 32 views: 160, 126, 78, 38 FPS; pose falls fast with size (Table 2 HiRoom AUC3 80.3 Giant, 58.7 Large, 19.0 Base) | ByteDance | Large is the smallest that holds pose | 2511.10647, depth_anything_3/ |
| pi3 | 2025-07 | depth and camera with no reference frame, one scale per sequence; Pi4's base, read for its training | arXiv; TeX read | idea only | 2507.13347, pi3/ |
| ViPE | 2025-08 | bundle adjustment with a metric depth prior | NVIDIA; Apache-2.0 | best package; our step 1 | 2508.10934, vipe/ |
| DVLT (Deja View) | 2026-05 | one VGGT-style block looped K times with step gates, any K in its training range from one checkpoint; shared block beats 16 distinct blocks (AUC@3 33.3 against 23.0, Table ablation_block) | NeurIPS 2026; TeX read | the loop Pi4 copies | 2605.30215, dvlt/ |
| MapAnything, Pi3X | 2025 | feed-forward reconstruction | Meta; - | not read | - |
| MegaSaM | 2024-12 | camera and depth from video | CVPR 2025 | TAPIP3D's camera; 5 times slower | - |
| WAFT | 2025-06 | optical flow without a cost volume: each step samples frame 2 features at the current flow (one sample per pixel, 1/2 res), a ViT over the whole map predicts the residual; 5 steps; Spring 1st (EPE 0.304); ablation: no warp 1px 9.44 vs 1.43, CNN update 2.93, cost volume at 1/8 1.74 at 2.2x memory | ICLR 2026, code out | read 14 Dec: TeX method, ablations, waft_a1.py | 2506.21526, waft/ (no summary file; notes in searches.md) |
| SEA-RAFT | 2024 | optical flow | ECCV 2024 | correlation code only: all-pairs volume once per pair, sampled per iteration | searaft/ |

### Does knowing objects make the depth better (23 Dec 2026)

Numbers in aux_depth/summary.md.

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| OCH3R | 2026-05 | per-pixel object coordinates beside depth: delta1 88.2 to 95.6; the whole shape adds 0.4 | ablation on tabletop, no code | the one clean gain | 2605.13018, och3r/ |
| MT-Depth | 2025-12 | depth completion with given instance masks: RMSE far better, MAE worse | arXiv; sparse depth input | weak evidence | 2512.04734, mt_depth/ |
| Depth Anything 3 | 2025-11 | sky and object masks in the teacher, only to mark where truth is undefined | no ablation | did not test it | 2511.10647, depth_anything_3/ |
| Auxiliary tasks for depth | 2025-01 | same images with segmentation: worse on 4 of 6 sets; with extra images better on most | arXiv | the gain is the extra images | 2501.12824, aux_depth/ |
| Depth Anything v1 | 2024-01 | section 3.3: class names beside depth gave nothing | no number given | the source of the known negative, on names, not shapes | 2401.10891, depth_anything_v1/ |
| Instance convolution | 2021-12 | no mixing across superpixel edges: sharper edges, whole depth slightly worse | arXiv; old | edges only | 2112.01521, inst_conv/ |

### Features that hold both the kind and which object (23 Dec 2026)

All of them side by side in mindi/summary.md. None scores thin things.

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| MINDI | 2026-12 | DINO tuned so half a patch's numbers say the kind, half which object: telling same-kind objects apart 38.5 to 87.2 ARI | preprint; TeX read; no code found | the idea exactly; no depth test | 2612.06304, mindi/ |
| EPS3D | 2026-06 | a kind head and an object head on a frozen VGGT-like trunk, each helping the other | ICML 2026; TeX read; code out | no depth test | 2606.08980, eps3d/ |
| FF3R | 2026-04 | VGGT with LSeg tokens mixed in, kind only | TeX read in parts | view quality up, no depth ablation | 2604.09862 |
| UNITE | 2025-12 | kind and object heads on VGGT: AbsRel 0.256 to 0.251 with the kind loss | arXiv; TeX read | small gain, object loss not tested | 2512.14364, unite/ |
| IGGT | 2025 | object numbers trained beside depth: better than VGGT on ScanNet++, slightly worse on ScanNet | ICLR 2026; TeX read in parts; code out | no controlled test | iggt/ |
| MGNiceNet | 2024-11 | panoptic and self-supervised depth: RMSE 7.9 to 7.1, but 7.8 when masks do not mark moving things | TeX read in parts | the gain is the motion masking | 2411.11466 |
| He 2023 | 2023-07 | depth per object 0.087 to 0.068, object pull on depth features 0.065 to 0.064 | ICCV 2023; TeX read | the clearest gain, from depth per object | 2307.14786, he_dps/ |
| X-Distill | 2021-10 | depth must be readable as 4 groups, poles among them: 0.110 to 0.106 | BMVC 2021; TeX read | kind only, small gain | 2110.12516, xdistill/ |

### Pixels voting for their object, and small ones (23 Dec 2026)

| Name | Date | What it is | Trust | Verdict | Link |
|---|---|---|---|---|---|
| SpatialEmbeddings | 2019-06 | pixels point to a middle and give their object's grouping radius; each object counts once in the loss | code read | closest code for our voting and grouping; no depth or real size; non-commercial | 1906.11109, spatial_emb/ |
| EmbedSeg | 2021-01 | the same in 3D, for microscopy volumes | code read | the 3D form of that loss | 2101.10033, spatial_emb/ |
| Dille et al. | 2024-09 | class-agnostic bottom-up segments by mean-shift on features | TeX read; no code found | per-object averaged losses | 2409.13687, spatial_emb/ |
| MambaPanoptic | 2026-05 | heat for middles picks a mask kernel per thing | TeX read by search | middles still used in a small model; COCO 45.6 PQ, behind Mask2Former | 2605.12640, panoptic_deeplab/ |
| Simple and Generalist Panoptic | 2024-08 | each pixel says its middle as sines and cosines | TeX read by search | closest to the leaders without queries, COCO 55.1 PQ; plain arrows 38.0, fixed 48.6 | 2408.16504, panoptic_deeplab/ |
| Panoptic-DeepLab | 2019-11 | middle heatmap plus arrows to it | TeX and code read | every setting against our middles.py; things only, stuff never has a middle; what replaced it and why | 1911.10194, panoptic_deeplab/ |
| WildDet3D | 2026-04 | prompt to a 3D box, log depth and log size | TeX read; training code out | per box, not voting | 2604.08626, spatial_emb/ |
| Boxer | 2026-04 | 2D box to a 3D box | TeX and code read; inference only | per box, not voting | 2604.05212, spatial_emb/ |
| UniC-Lift | 2025-12 | tags on Gaussians, triplets drawn at outlines: PQ 83.7 to 89.0 | TeX read by search; fitted per scene | how others treat unsure tags at edges | 2512.24763, uniclift/ |
| GARField | 2024-01 | groups by HDBSCAN, edge leftovers go to the nearest group in space | one section read | no number for it | 2401.09419, uniclift/ |
| Recurrent Pixel Embedding | 2017-12 | mean-shift grouping inside training | one section read | the grouping loss idea, older | 1712.08273, uniclift/ |

### Depth through a plane or an object, losses for local shape (23 Dec 2026)

Numbers in p3depth/summary.md and moge1/summary.md.

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| RoSAMDepth | 2026-10 | self-supervised driving depth, SAM masks in training; forcing depth consistent inside a mask made it worse, pulling the features together helped a little | arXiv; TeX read in parts | not centre plus offset | 2610.38587, rosamdepth/ |
| InstanceDepth | 2025 | corrects depth per object with masks and shape priors: REL 0.0506 to 0.045 on its own set | ICCV 2025; tables read | objects help, masks needed to learn | github ViktorLiang/GID |
| MoGe-1 | 2024-10 | spheres aligned on their own: local point Rel 7.47 to 7.16 | CVPR 2025; TeX read | the spheres do position, a gradient loss does surface | 2410.19115, moge1/ |
| DID-M3D | 2022-07 | surface depth plus offset to the car's centre, averaged: AP3D 11.24 to 16.12 | ECCV 2022; TeX read | the nearest to votes for a middle; scores the centre only | 2207.08531, p3depth/ |
| P3Depth | 2022-04 | pixels borrow plane coefficients from a seed pixel: A.Rel 0.142 to 0.116 | CVPR 2022; TeX read | sharing wins, the representation alone does not; weak on far things | 2204.02091, p3depth/ |
| PlaneTR, PlaneRCNN | 2021, 2018 | depth from detected planes | ICCV 2021, CVPR 2019; tables read | never compared with plain depth | 2107.13108, 1812.04072 |

### Depth or shape as surfaces, and a fixed set of street things (26 Dec 2026)

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| Pixel-wise Planarity | 2026-09 | MoGe-2 plus a flatness head, flat pixels grown into planes; on streets 93.2% within 2 cm of the plane against ZeroPlane 44.5 | ECCV 2026; TeX in part; code and weights MIT | easiest to try for road and walls; thin things named as a limit | 2609.13246, planarity/ |
| PLANA3R | 2025-10 | one flat piece per patch, no per-pixel output; NYUv2 Rel 0.132 against MASt3R 0.152 | NeurIPS 2025; TeX in part; code Apache-2.0, weights open | the per-patch idea, rooms only | 2510.18714, plana3r/ |
| ZeroPlane | 2025-06 | one image to plane masks with facing and distance, some street training | CVPR 2025; TeX in part; code MIT, weights open | beaten on streets by Pixel-wise Planarity | 2506.02493, zeroplane/ |
| Gamma-from-Mono | 2025-12 | one road plane plus height over depth per pixel | 3DV 2026; TeX in part; no code link | road only | 2512.04303, gamma_from_mono/ |
| Plane2Depth | 2024-09 | depth mixed from learned planes; NYU 0.086 to 0.084 | arXiv; tables only | almost no gain | 2409.02494, plane2depth/ |
| SuperQuadricOcc | 2025-11 | driving scene as 1600 superquadrics, scored on coarse voxels | arXiv; TeX in part; code out | too coarse | 2511.17361 |
| SVII-3D | 2026-01 | about ten kinds of street thing found and placed by crossing rays; 0.118 and 0.137 m off | arXiv; TeX in part; no code link | place only, no shape | 2601.10535, svii3d/ |
| Asset Harvester | 2026-04 | driving crops to whole cars and people as Gaussians | arXiv; TeX in part; code Apache-2.0, weights open | cars and people, about 16 GB | 2604.18468, asset_harvester/ |
| Unposed-to-3D | 2026-04 | car photos to a whole car at real size | arXiv; tables only; no code link | cars only | 2604.19257, unposed_to_3d/ |

| Q-SLAM | 2024-03 | one quadric fitted to each SAM piece, depth read back from it: 3.23 to 2.76 cm | CoRL 2024; TeX in part; no code link | nearest to one tag, one curved surface; fitted after, rooms, small pieces skipped | 2403.08125, q_slam/ |
| QGS | 2024-11 | curved splats hit by the ray; F1 0.45 against 0.37 when held flat | ICCV 2025; TeX in part; code out, fitted per scene | curved beats flat; no groups | 2411.16392, qgs/ |
| GeoDepth | 2025-06 | facing and distance per pixel, pushed to agree, on driving: KITTI Sq Rel 0.751 to 0.694 | CVPR 2025; slides only; no code found | planes alone give 0.740; agreement and edges do the rest | geodepth/ |
| SuperPrimitive | 2023-12 | each SAM piece a shape from its normals, one scale each; camera error 0.153 against 0.208 flat | CVPR 2024; TeX in part; code out | curved beats flat; not a few numbers | 2312.05889, super_primitive/ |
| RAFT-3D | 2020-12 | learned vectors softly group pixels, one least-squares motion per group; no masks needed | CVPR 2021; TeX in part; code BSD-3 | the soft tag, for motion not surfaces | 2012.00726, raft_3d/ |
| Improved Convex Decomposition | 2024-05 | a room as 12 to 36 convex blocks, 4 to 6% off the true depth | arXiv; TeX in part; no code link | needs depth first; fails on thin things | 2405.19569, convex_decomposition/ |

### Keeping depth edges and thin things sharp from one image (23 Dec 2026)

Numbers in mda/summary.md.

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| MoGe-3 | 2026-07 | sparse 3D refiner: local 3D up, boundary F1 only 15.6 to 16.0 | TeX read; code out, weights non-commercial | not the fix for melting edges | 2607.17967 |
| MDA | 2026-06 | 4 depths a pixel trained as a mixture, the likeliest picked: edge error 57 to 25 on DA3; averaging them 114 | TeX and code read; Apache-2.0, large weights only | the closest to our melting pole | 2606.02552, mda/ |
| SurGe | 2026-05 | attention decoder and point gradient loss: 0.2 to 1.4 points of F1 over MoGe-2 at one resolution | TeX read; no code found | small | 2605.31577 |
| SHED | 2026-01 | depth through learned segments: edge error 6.40 to 5.71 and 1.44 to 0.61 over DPT | TeX read; no code found; old baseline | grouping helps edges; shares, not a pick | 2601.22529, shed/ |
| InfiniDepth | 2026-01 | depth asked at any point; best or second F1, at higher resolution | CVPR 2026; code out | sharp from resolution | 2601.03252 |
| MoE3D | 2026-01 | several depths blended on VGGT: F1 0.232 to 0.319 on NYU | TeX read; code not found | MDA's copy of it hardly helped | 2601.05208, moe3d/ |
| Pixel-Perfect Depth | 2025-10 | diffusion on pixels | code and weights out | slow, mixed evidence | 2510.07316 |
| VisTa3D | 2026-08 | real thin objects with scanned truth: VGGT AbsRel 0.215 whole image, 0.262 on the object | TeX read | a test, its fix is touch | 2608.20740, surge/ |
| HD-VGGT | 2026-03 | high-resolution branch on VGGT | TeX read in parts; thin things in pictures only | no thin number | 2603.27222 |
| Fin3R | 2025-11 | VGGT's encoder fine-tuned by distilling MoGe, decoder frozen | NeurIPS 2025; TeX read in parts | sharper, still below MoGe | 2511.22429 |
| UCorr | 2025-09 | wire mask beside wire depth: AbsRel 0.606 to 0.564 | TeX read in parts | class mask helps wires a little | 2509.14989, surge/ |
| MoDOT | 2025-05 | occlusion edges beside depth help more than object outlines | TeX read; no edge score | whole depth only | 2505.21231, modot/ |
| Layered depth refinement | 2022-06 | given a mask, each pixel takes object or background depth: 2.07 to 1.49; one depth with the mask as input 1.60 | CVPR 2022; TeX read; no code found | the one direct test of the pick | 2206.03048, layered_refine/ |

### Do depth and 3D encoders know objects, against the DINO they start from (17 Dec 2026)

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| Depth Anything v1 | 2024-01 | Table 11, encoder fine-tuned per task: ADE20K mIoU DINOv2 58.8, DA 59.4; kept by a feature alignment loss to frozen DINOv2 | CVPR 2024 | depth training with that loss keeps semantics | 2401.10891, depth_anything_v1/ |
| PanSt3R | 2025-06 | Table 4, frozen features, trained mask decoder, ScanNet++ panoptic PQ: MUSt3R 46.4, DINOv2 35.7, both 50.4 | ICCV 2025 | the one test of a multi-view 3D model's features against DINOv2 on instances: 3D wins, both best | 2506.21348, panst3r/ |
| Multi-View Foundation Models | 2025-12 | Table recon_vs_lift: ImageNet KNN top-1 DINOv2 62.50%, VGGT encoder 8.39% | arXiv | VGGT's encoder loses class semantics | 2512.15708, multiview_fm/ |
| FiT3D | 2024-07 | DINOv2 fine-tuned through 3D Gaussians, concatenated with the original: ADE20K 44.28 to 45.93, VOC 81.14 to 82.35 (ViT-S) | ECCV 2024 | 3D-aware fine-tuning adds a little | 2407.20229, fit3d/ |
| Splat and Distill | 2026-02 | same idea, ViT-B: ADE20K mIoU DINOv2 40.78, FiT3D 48.29, MEF 45.14, SnD 50.01; VOC 83.00, 85.08, 80.82, 85.75 | ICLR 2026 | adds; correspondence-only fine-tuning (MEF) loses VOC | 2602.06032, splat_distill/ |
| Lexicon3D, Probing3D, Feat2GS | 2024 | probes of 2D encoders; no DUSt3R, VGGT or depth model on a segmentation task | NeurIPS, CVPR 2024 | do not answer it | 2409.03757, 2404.08636, 2412.09606 |

### Which frozen reader for objects as shapes with places and turns (26 Dec 2026)

No paper read tests Pi4's features, or compares readers, on object shape, size or pose over a video.

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| MoCA4D | 2026-11 | frozen DA3, one query per boxed object, turn and move per frame: MOVi-F rotation error 2.88 deg, SM4RT 3.96 | arXiv; no code found | closest to a slot with a place and turn; it is given the box | 2611.34370, moca4d/ |
| VGGT-Det | 2026-03 | frozen VGGT, 256 object queries, 3D boxes: ScanNet mAP@0.25 46.9 | CVPR 2026 | DETR on a frozen reader works; static rooms, no DINO test | 2603.00912, vggt_det/ |
| GeoUP | 2026-08 | same detector, 12 blocks fresh or from VGGT's weights: nuScenes mAP 52.1 to 54.6 | arXiv; controlled | geometry weights help 3D boxes; tuned, not frozen | 2608.13147, geoup/ |
| Entity3R | 2026-11 | VGGT-Omega plus DINOv3, encoders frozen or tuned: VIPSeg 63.3 to 71.2, Waymo 35.1 to 40.3 | arXiv | tuning the reader helps masks | 2611.35909, entity3r/ |
| SegVGGT | 2026-03 | VGGT frozen or LoRA: ScanNet200 23.4 to 31.9 mAP | ECCV 2026 | same | 2603.19926, segvggt/ |
| PhyVGGT | 2026-11 | part queries on frozen VGGT: turn by a rigid fit on matches 60.4%, guessed directly 2.0% (Arti4D) | arXiv | the turn is in the matches, hard to read straight out | 2611.22244, phyvggt/ |
| Probe of 3D in video models | 2025-12 | frozen features, CO3Dv2 point error: DINOv2 0.559, V-JEPA 0.439, WAN2.1-14B 0.284, Fast3R 0.262 | CVPR 2026 | geometry models lead; whole scene, not objects | 2512.19949, video_probe3d/ |
| Probe of 14 image and language models | 2026-03 | YCB-Video object turn: all about 0.70 R2, Qwen's vision part included | arXiv; no geometry model in it | does not pick a reader | 2603.06459 |

## Training data and generators

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| WROP | 2026-09 | 150 object-permanence tasks from Blender generators, 1.5M clips, a 16B world model | arXiv; data and weights out (abstract) | maybe hidden-object test clips | 2609.28654 |
| IPE-Sim | 2026-12 | 22,795 MuJoCo kitchen clips with per-pixel physics | release not stated | no 3D tracks | 2612.06280 |
| GameRealm | 2026-11 | 120M frames from over 50 unnamed games, plugin capture: metric depth, camera, 3D tracks tied to mesh triangles; no meshes, poses, masks or physics; Pi4's largest motion source (20.5%) | HF InternRobotics/GameRealm, CC BY-NC 4.0; capture plugin not out | most game-like variety; +1.2 AJ3D for TAPIP3D on TAPVid-3D | 2611.23140 |
| TrajRealm | 2026-11 | game footage with 3D tracks | CC BY-NC-ND | no | 2611.27136 |
| Moving6DPoSe | 2026-09 | thrown and falling objects, 6D poses | not read | no | 2609.26161 |
| RigidBench | 2026-08 | photo-real Blender and Bullet clips with true physics | code out | hidden points from meshes | 2608.15555, rigidbench/ |
| PhyParam | 2026-07 | 130K videos with physics labels | release promised | wait | 2607.18924 |
| Cosmos 3 SDG-PhyxSim | 2026-06 | Isaac Sim clips, replayable USD, mass and friction | NVIDIA; OpenMDW | physics values; fixed cameras | 2606.02800 |
| Syn4D | 2026-05 | UE5 Lumen, 30 Fab scenes, 585 BEDLAM2 people, 1,674 animated Objaverse objects, 8 cameras, 4.7K clips; depth, camera, masks, per-vertex tracks, object meshes, rigs and skinning (metadata/new_weight_bone) | HF card CC BY 4.0, not gated; render code not out | best owned-scene truth; no physics, no street traffic | 2605.05207 |
| WorldRover | 2026-08 | UE, minute-long routes; depth, camera, actions; third-person part adds flow and 2D/3D tracks | abstract only; data not out | wait | 2608.15659 |
| OmniWorld-Game | 2025-09 | ReShade depth from commercial games, 96K clips, 18.5M frames; poses estimated, flow, foreground masks | non-commercial; DA3 and Pi4 train on it | game look, no object truth | 2509.12201 |
| BEDLAM2 render tools | 2025-11 | UE5.3 tools for SMPL-X people in bought scenes | research only, no redistribution | people only | 2511.14394 |
| RealDriveSim | 2025-06 | Parallel Domain streets, 6,691 clips of 2 s at 10 Hz, moving traffic; depth, pose, flow, classes; every vertical pole, light and sign has its own id kept over frames (checked in 3 clips), OtherPole and powerlines only a class | CC BY 4.0, direct zips; full RGB 367 GB, depth 606 GB; 90 rain, night and fog clips 13 GB | best ready street set for poles | 2506.16319, realdrivesim.github.io |
| DDOS | 2023-12 | low drone flights, 340 x 100 frames, 10 Hz; depth, pose, flow, wire and pole class masks, no ids | CC BY-NC 4.0, HF, 136 GB | thin labels, not street level | 2312.12494 |
| SEED4D | 2024-12 | CARLA; static part 212K images with depth, instance masks, poses; dynamic part 10.5K x 100 steps, masks and depth there not confirmed | CC BY-SA 4.0; 483 GB and 1.48 TB | big; its generator is the use | 2412.00730 |
| R3ST | 2025-12 | intersections from fixed street cameras | TeX read in parts | camera does not move | 2512.16784 |
| SHIFT | 2022-06 | CARLA, 4,800+ clips at 10 fps, depth, instance masks, ids for 6 moving kinds | CVPR 2022; download did not answer from here | poles only a class | 2206.08367 |
| Virtual KITTI 2 | 2020-01 | 5 streets in 10 variations, 2 cameras, 42,520 images; depth, pose; ids for vehicles, poles and signs only a class | CC BY-NC-SA 3.0, about 16 GB | smallest, easy to fetch | - |
| SAIL-VOS 3D | 2021 | GTA V frames with per-frame object meshes, amodal masks | by request (snippet) | only game set with meshes | - |
| TartanAir V2, TartanGround | 2025 | about 70 UE scenes, RGB-D, poses; static | TartanGround CC BY 4.0 (mirror) | Depth Pro 2 trains on them; no motion | 2505.10696 |
| CARLA 1.0 | 2026-11 | own UE5 fork, Town01-15, depth, instance masks | open (licence not rechecked) | streets; no mesh or SMPL export | - |
| SimWorld | 2025 | UE5 procedural city, RGB, depth, segmentation | Apache-2.0 | streets; pose and mesh export not confirmed | - |
| UnrealZoo | 2024-12 | about 100 UE worlds through UnrealCV | Marketplace asset licences | scene variety | 2412.20977 |
| UrbanVerse | 2025-10 | streets rebuilt from city tours, about 375 scenes in OpenUSD, every object its own file; 102K street assets at real size | ICLR 2026; HF, CC BY 4.0 and ODC-BY; about 1.2 TB; needs Isaac Sim | whole objects; videos must be rendered | 2510.15018, urbanverse/ |
| SS3DM | 2024-10 | CARLA with the town meshes (8 OBJ, 1.0 to 6.6 GB, named parts), 28 drives, 81K pictures, depth, instance masks | NeurIPS 2024; HF, not gated, 166.9 GB; CC BY-NC-ND on the card | quickest street truth as meshes | 2410.21739, ss3dm/ |
| KITTI-360 | 2021-09 | real suburbs, 73.7 km; every thing a box or ellipsoid in 3D, poles too, one id over the drive | free after registration, CC BY-NC-SA 3.0 | only real streets with shapes as truth; a pole is its box | 2109.13410, kitti360/ |
| MetaUrban, URBAN-SIM | 2024-07 | made-up sidewalks and streets with 10,000 street objects; pictures, depth, classes | ICLR 2025; Apache-2.0 | a generator, endless streets | 2407.08725 |
| SpatialLM data | 2025-06 | rooms as points with walls, doors and boxes as text | HF, CC BY-NC 4.0, 535.8 GB | rooms | 2506.07491, spatiallm/ |
| Aria Synthetic Environments | 2024-03 | 100K rooms: video, depth, instance masks, layout commands; object boxes not public as of Sep 2024 | Meta; how to get it not checked | rooms, video with commands | 2403.13064, scenescript/ |
| MatrixCity | 2023 | UE5 City Sample, static | CC BY-NC | city look, no motion | - |
| Matrix-Game, Hunyuan-GameCraft, Aether | 2025 | world models trained on GTA5, Cyberpunk, Horizon captures | data not released | no | - |
| PhysInOne | 2026-04 | UE5 Chaos, friction, density, restitution | data licence unclear | best physics values; 107 TB | 2604.09415 |
| PhyCo | 2026-04 | PyBullet and Blender, friction and restitution | not read | no | 2604.28169 |
| SynthVerse | 2026-02 | Blender and Isaac, people, tracks | CC BY-NC-SA | about 1 AJ3D on real tests | 2602.04441 |
| Schlepp | 2026 | people carry objects in rooms, six cameras, tracks | Meta; CC BY-NC | maybe; motion not physical | - |
| sim2art, PokeNet, Arti4D | 2025-26 | joints in video | not read | only for checking joints | 2512.07698, 2602.02741, 2509.01708 |
| Infinigen Indoors, Infinigen-Articulated | 2025 | procedural Blender rooms; joints to MJCF | BSD-3 | best scene fit | 2505.10755 |
| RoboCasa, RoboCasa365 | 2024-26 | 2,500 MuJoCo kitchens | MIT, CC BY | cheapest MuJoCo side | - |
| ManiSkill3, SAPIEN | 2024-10 | GPU physics, rasterised | open | game-like | 2410.00425 |
| BEHAVIOR-1K, OmniGibson | 2024-03 | PhysX scenes with physical properties | Stanford | heavy | 2403.09227 |
| Stereo4D | 2024 | real video, seen 3D tracks | labels CC BY 4.0 | real, seen only | - |
| PointOdyssey | 2023-07 | Blender generator, people, long tracks | ICCV 2023; MIT | maybe, no physics | 2307.15055, pointodyssey/ |
| Physion++ | 2023-06 | ThreeDWorld, mass, friction, elasticity | MIT | maybe; fixed camera | 2306.15668 |
| Dynamic Replica | 2023-05 | scanned rooms, people, phone-like paths | Meta; CC BY-NC | camera paths to copy | 2305.02296 |
| Kubric, MOVi | 2022 | PyBullet and Blender generator | Google, CVPR 2022; Apache | our base | google-research/kubric |
| PartNet-Mobility | 2020-03 | 2,346 articulated URDF models | gated | joint source | 2003.08515 |
| Poly Haven | - | CC0 HDRIs, floors, models | CC0 | quick fix for floors | - |
| HSSD, Replica, 3D-FRONT | - | scanned or designed rooms | non-commercial | fallback | - |
| InteriorNet, TartanAir | - | synthetic shake on camera paths | - | fallback for shake | - |
| Genesis, Madrona, MuJoCo Warp renderer | 2025-26 | fast renderers | speed claims | not realistic | - |
| Isaac Sim Replicator Agent | 2026 | scripted scenes with animated people | NVIDIA | possible for people | - |
| GameFactory-3A | 2026 | coding agent makes game assets | Apache | no | - |
| MuBlE, physgen | - | MuJoCo or PyBullet plus Blender | - | no | - |

### Training on made-up scenes of basic shapes (27 Dec 2026)

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| SimpleProc | 2026-04 | made-up scenes only, many-view depth on real pictures: about equal to twice as many curated pictures; plain primitives the worst shapes, 71.8 against 76.8 | arXiv, Princeton; paper read; code BSD-3 | what makes made-up scenes carry over | 2604.04925, simpleproc/ |
| MegaSynth | 2024-12 | 700K made-up rooms of primitives, then 6.7K real scenes: 25.5 dB, real only 23.9, made-up only 21.5 | CVPR 2025; TeX read; generator out, CC BY-NC-SA | nearest generator, saves the true split | 2412.14166, megasynth/ |
| LRM-Zero, Zeroverse | 2024-06 | 400K made-up objects of 1 to 9 primitives, 1.6 to 2.2 dB below Objaverse | NeurIPS 2024; TeX read; generator out | how to join and cut; saves the split | 2406.09371, lrm_zero/ |
| RGBSQGrasp | 2025-03 | superquadrics learnt in simulation, from points of estimated depth | arXiv; TeX in part | carries over, but through depth | 2503.02387 |
| Primitive3D | 2022 | random CSG trees with part labels, pretraining for point clouds | ECCV 2022; TeX in part | the known split as the label, no pictures | primitive3d/ |
| bevy_zeroverse | 2026 | Rust renderer of Zeroverse objects and rooms, moving people, depth | code only, not run | not Blender | github.com/mosure/bevy_zeroverse |

Not found: anyone who teaches pictures of whole made-up scenes to primitives with the known split as the truth.

## People with objects (motion sources)

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| RoboMoCap | 2026-11 | 200+ h, object transport while walking | not read | check | 2611.10994 |
| InterMimicGen | 2026-10 | humanoid robot data flywheel | not read | no | 2610.06850 |
| HiPHI | 2026-08 | 617 h, 40 object meshes with poses, BVH body | gated | largest; no SMPL-X, no hands | 2608.16222 |
| EgoInteract | 2026-05 | Unity, procedural grasp, head camera | release said | closest generator, not natural | 2605.18214 |
| Dex2HOI, Uni-HOI, MP-HOI | 2026 | text to human-object motion | not out | not usable yet | 2605.30444, 2604.27491, 2602.10659 |
| NymeriaPlus, Nymeria | 2026-03 | Xsens body, object boxes | Meta | no handled objects | 2603.18496 |
| SHOW3D | 2026-03 | real hands and objects, mobile rig | CVPR 2026 | no, as HOT3D | 2603.28760 |
| BEDLAM2 | 2025-11 | synthetic people from AMASS, no held objects | MPI | body source | 2511.14394 |
| PhysHSI | 2025-10 | robot carries a box in Isaac Gym | code | no, robot body | 2510.11072 |
| InterAct | 2025-09 | one SMPL-H format over many HOI sets | non-commercial | the loader | 2509.09555 |
| PA-HOI | 2025-08 | 562 pick-and-place sequences with weight | not read | maybe | 2508.06205 |
| Half-Physics | 2025-07 | SMPL-X plus simulated object response | not read | no video | 2507.23778 |
| HUMOTO | 2025-04 | Mixamo skeleton, 63 objects | arXiv | no | 2504.10414 |
| InterMimic | 2025-02 | one policy imitates human-object mocap in Isaac Gym | CVPR 2025; MIT | best physical carry, large objects | 2502.20390 |
| CHOICE | 2024-12 | pick and place in furnished rooms | release unknown | maybe | 2412.06702 |
| HOT3D | 2024-11 | real Aria, MANO hands, 33 objects | Meta | real hands, no body | 2411.19167 |
| TRUMANS | 2024-03 | SMPL-X in 100 room replicas | form | whole room; small carry unclear | 2403.08629 |
| ParaHome | 2024 | SMPL-X and hands, 22 objects, a home | CC BY-NC-SA | best small-object plus walking | - |
| OakInk2 | 2024 | SMPL-X, MANO, bimanual tasks | licence unknown | tabletop | - |
| HIMO | 2024 | 53 small objects, tabletop | research use | tabletop only | - |
| HODome, CORE4D | 2023-24 | large objects, dome or two people | - | large objects | - |
| CHOIS | 2023-12 | text and waypoints to human and object motion | MIT | fallback | 2312.03913 |
| OMOMO | 2023-09 | 10 h, 15 large objects | MIT | no for a cup | 2309.16237 |
| ARCTIC, HOI4D, TACO | 2022-23 | hands and objects, tabletop or ego | - | no body or tabletop | - |
| InterCap | 2022 | SMPL-X, cup and bottle, fitted objects | research use | partly | - |
| BEHAVE | 2022 | SMPL, large objects | gated | partly | - |
| GRAB | 2020 | SMPL-X and MANO grasps, 51 objects | MPI, ECCV 2020 | best for grasp and lift | - |
| AMASS | 2019 | body mocap, no objects | non-commercial | walking source | - |
| PhysHOI, SkillMimic | 2023-24 | ball skills in Isaac Gym | - | no | - |
| FORCE | 2024 | mocap of carry, push, pull | MPI | no video | - |
| GIMO, EgoBody | 2022 | body and scene, no handled objects | - | no | - |

## Standard models, read for how a part is normally done

World models read on 13 Dec 2026 for how a guess (prior) is trained to run without images (searches.md, "Search: learned physics for the guess").

| model | paper | what we read it for | summary |
| --- | --- | --- | --- |
| Self Forcing | arXiv 2506.08009 | training on its own rollout beats teacher forcing and Diffusion Forcing frame by frame (84.3 / 80.3 / 77.2); parallel pre-training then sequential post-training | self_forcing/ |
| Diffusion Forcing | arXiv 2407.01392 | a noise level per frame, so fully noised frames act as hidden; parallel; rolls out far past training length | diffusion_forcing/ |
| DreamerV3 | arXiv 2301.04104 | one-step prior trained by KL to the posterior (dynamics 1.0, representation 0.1, 1 free nat); 45 open-loop frames | dreamerv3/ |
| PlaNet | arXiv 1811.04551 | RSSM prior and posterior; latent overshooting did not help the RSSM | planet/ |

Training on own predictions, read on 15 Dec 2026 for a cheap post-training on the tracker's own poses (searches.md, "Search: training on own predictions cheaply").

| model | paper | what we read it for | summary |
| --- | --- | --- | --- |
| Aurora | arXiv 2405.13063 | roll-out fine-tuning by a replay buffer: each step takes a start from the buffer, predicts one step with gradient, writes the prediction back; fresh data every 10 steps, 4000 starts; "without extra memory or speed penalties" | aurora/ |
| Stable Video Infinity | arXiv 2510.09212 | a bank of the model's own errors (up to 500 per timestep), injected into clean inputs with p 0.5; no rollout in the step | svi/ |
| Resampling Forcing | 2025 | history made by the online model under no_grad, frame by frame, then one parallel step; sequential resampling beats parallel (90.46 vs 88.01) | resforce/ |
| BAgger | 2025 | DAgger rounds for video models: roll out once per round, aggregate, retrain | bagger/ |
| CAT-K | CVPR 2025 | traffic sim agents: one sequential rollout picking the closest of top-K tokens, then a parallel step to the truth | catk/ |
| PRA | 2025 | image AR: a second parallel pass from perturbed states, stop-gradient; exact rollout over 100 times slower | pra/ |
| Parallel scheduled sampling | arXiv 1906.04331 | K parallel passes, mix gold and own outputs per position, loss on the last; 1 pass at p 0.5 enough, 25% slower than teacher forcing, sequential 360 times slower | sst/ |
| Scheduled sampling for transformers | arXiv 1906.07651 | two-pass decoder; backprop through the first pass much worse | sst_transf/ |
| DART | arXiv 1703.09327 | noise on the expert's actions fitted to the learner's own error; matches DAgger at 3 times less compute | dart/ |
| Stochastic PushForward | arXiv 2508.18565 | offline rollout from true states, Bernoulli mix of true and own inputs in one-step training | spf/ |
| GenCast | 2023-12 | diffusion, no own predictions in training; GraphCast backprops 12 steps | gencast/ |
| AReaL | arXiv 2505.24298 | async LLM RL: rollouts up to 8 policy versions stale do no harm with the decoupled PPO loss (AIME24 41.0 to 42.2 vs 42.0), 16 drops to 38.7 | areal/ |
| PipelineRL | arXiv 2509.19128 | up to 16 optimizer steps per rollout batch indistinguishable; 32 unstable | pipelinerl/ |
| ARTrack, ARTrackV2 | CVPR 2023, 2024 | SOT sequence-level training: whole clip under no_grad in eval mode, own boxes as the previous-box window, then a parallel step; the same as our post-training | artrack/ |
| DeepIM | arXiv 1804.00175 | pose refiner from truth plus noise (15 deg, 1/1/5 cm); predicted pose becomes the next training input, detached | deepim/ |
| se(3)-TrackNet | arXiv 2007.13866 | 6D tracker from truth plus Gaussian noise (2 cm, 15 deg), no own drift | se3tracknet/ |
| MOTRv2, CO-MOT, MeMOTR, SambaMOTR | 2022-2024 | track queries chained over 5-frame clips with full backprop; SambaMOTR 10 frames, gradient on the last 5 | motrv2/, comot/, memotr/, sambamotr/ |
| Track-On2, TAPNext, TAPNext++, AllTracker | 2025 | no own coordinates fed back; longer training clips instead | track_on2/, tapnext/, tapnextpp/, alltracker/ |
| BundleSDF | arXiv 2303.14158 | pose graph, nothing learned on own drift; keyframe rules from its code (see the keyframe table) | bundlesdf/ |

Read from their code on 13 Dec 2026 to check our tracker against the field's standard parts (searches.md, "Check: standard parts of the tracker").

| model | paper | what we read it for | summary |
| --- | --- | --- | --- |
| SAM 3 | arXiv 2511.16719 | tracker as SAM 2 at 1008 px: spatial memory of up to 4 prompted + 6 recent frames, 16 object pointers; recent frames picked among those where object score x IoU > 0.01; 3.1 Multiplex shares one memory per 16 objects and adds past image features as keys; detector losses | sam3/ |
| Mask2Former | arXiv 2112.01527 | per-query mask = query . pixel embedding; per-mask BCE 5 + dice 5 on 12544 sampled points, class 2, no-object 0.1, every layer (config only) | mask2former/ |
| kMaX-DeepLab, MaX-DeepLab (with Panoptic-DeepLab, Contrastive Lift, Lovasz panoptic, PanSt3R, Pano3D) | arXiv 2012.00759; 2306.04633, 2106.04555, 2506.21348, 2606.14307 | how stuff is taught beside things, and small against big: average per mask, or draw pixels by one over their mask's area; the tag loss helps things and hurts stuff, a kind per pixel helps stuff | kmax/ |
| SAM 2 | arXiv 2408.00714 | memory of the prompted frame plus 6 recent, RoPE, object score, focal 20 dice 1, 8-frame clips, grad clip 0.1 | sam2/ |
| YOLO26 | arXiv 2606.03748 | box as 4 edge distances, CIoU 7.5, grad clip 10, linear lr decay, EMA | yolo26/ |
| D-FINE | arXiv 2410.13842 | box refined per decoder layer with the reference detached, L1 5 GIoU 2, box MLP position code, grad clip 0.1 | dfine/ |
| RF-DETR | arXiv 2511.09554 | COCO real-time leader by AP (N 48.0 to 2XL 60.1, Max 61.8); LW-DETR on DINOv2, two-stage; box as shift and log-scale on the reference box (bbox_reparam: cxcy = d*ref_wh + ref_cxcy, wh = exp(d)*ref_wh), L1 5 GIoU 2; code rfdetr/models/lwdetr.py read by an agent; masks: top-scoring picture tokens as queries, one map resized to 1/4, 312 to 768 px doubles small AP | rfdetr/ |
| GTR, EdgeCrafter | arXiv 2609.26590, 2603.18739 | fastest instance masks of 2026: 640 px, 300 queries from the picture, 49.8 AP at 2.5 ms on a 4090 | gtr/ |
| Mask DINO | arXiv 2206.02777 | queries started from the top-scoring picture tokens: 39.6 mask AP before any decoder layer, 1.1 with learned ones | maskdino/ |
| BUTR, DQ-DETR | arXiv 2610.33430, 2404.03507 | query count set per picture, up to 1500; how many matters, not which; boxes only | dqdetr/ |
| EdgeTAM | arXiv 2501.07256, CVPR 2025 | faster SAM 2, 16 fps on a phone; follows what it is prompted with, finds nothing itself | tables only |
| DEIMv2 | arXiv 2509.20787 | D-FINE decoder, per-edge distributions (FDR); X 57.8 AP; MAL 1, FGL 0.15, DDF 1.5, L1 5, GIoU 2 | not cloned |
| MOTIP | CVPR 2025 | ID prediction over past embeddings, no recurrence, 30-frame clips with 4 frames trained | motip/ |
| T6D-Direct | arXiv 2109.10948 | DETR-style multi-object 6D pose with Hungarian matching (YCB-V): symmetry-aware rotation loss (min over model points); Table 3: pose term in the matching cost 42.8 / 71.7 ADD(-S) / AUC against 48.7 / 74.6 without it; egocentric 6D rotation 47.0 against allocentric 42.9 (read by an agent from the abstract page and tables) | not cloned |
| MOTR | arXiv 2105.03247 | track queries carried undetached, reference detached, clips grown 2 to 5, grad clip 0.1 | motr/ |
| CoTracker3 | arXiv 2410.11831 | CNN on the full frame then 7x7 correlation, coords detached per iteration, OneCycle, grad clip 1 | cotracker3/ |

Does each object read the whole image or a crop around it (14 Dec 2026, searches.md, "Search: whole image or crop per object").

| model | paper | how an object reads the image; resolution; many objects | summary |
| --- | --- | --- | --- |
| VidEoMT | arXiv 2602.17807, CVPR 2026 | whole image, queries inside the last 4 ViT blocks, stride 16 at 640; 200 queries; VIPSeg 55.2 VPQ at 75 fps vs DVIS-DAQ 57.4 at 4 fps | videomt/ |
| VOS-Agent | arXiv 2608.12721, LSVOS 2026 MOSEv2 1st | SAM 3 whole frame; only objects with a tiny first mask also go to a crop tracker (SUTrack) whose box prompts SAM 3: +2.75 J&F | vos_agent/ |
| LoRATv3 | arXiv 2612.00520 | single-object crop, wide (8x) with a foveated resize beats a tight 4x crop: LaSOT 74.74 vs 62.15 | lorat3/ |
| PVUW 2026 MOSEv2 entries | arXiv 2604.00395, 2603.23788 | SAM 3 whole frame; 3rd place infers at 1288 instead of 1008 | pvuw5_1st/, pvuw5_3rd/ |
| VIGIL | arXiv 2611.38601 | VLM zoom crops as a check on SAM 3; small gain (SA-V test 84.8 to 85.6) | evidence_vos/ |
| MOSEv2 | arXiv 2508.05630 | benchmark: half the masks under 1% of the frame; "limited input resolutions ... lose fine details" | mosev2/ |
| ViTMatte | arXiv 2305.15272 | small convolutions on the picture at 1/2, 1/4, 1/8 joined into the upsampling of a 16 px ViT; also how SAM 2, DINOv3, DEIMv2, ViT-Adapter, EoMT and the feature upsamplers do it | vitmatte/ |
| EoMT | arXiv 2503.19108, CVPR 2025 | whole image, stride 16 at 640, masked attention annealed away; 56.0 PQ at 128 fps | eomt/ |
| SeC, SAM2Long, DAM4SAM, SAMURAI | arXiv 2507.15852, 2410.16268, 2411.17576, 2411.11922 | SAM 2 whole frame at 1024 with memory add-ons; no small-object trick | sec/, sam2long/, dam4sam/, samurai/ |
| DVIS++, DVIS-DAQ, CAVIS, OMG-Seg | arXiv 2312.13305, 2404.00086, 2407.03010, 2401.10229 | Mask2Former segmenter per frame; tracker reads only queries (CAVIS adds mask-boundary pooling) | dvispp/, dvis_daq/, cavis/, omgseg/ |
| Cutie | arXiv 2310.12982, CVPR 2024 | whole stride-16 map at 480p, fg/bg masked attention, decoder up to stride 4 with skips; objects batched, 36.4 to 29.9 fps at 5 objects | cutie/ |
| OSTrack, ODTrack, LoRAT, ZoomTrack | arXiv 2203.11991, 2401.01686, 2403.05231, 2310.10071 | single-object crop: search 4x to 5x the box side, 256 to 384 px; ZoomTrack's non-uniform zoom beats a bigger uniform input | ostrack/, odtrack/, lorat/, zoomtrack/ |
| SCFlow | CVPR 2023 | 6D refiner: RAFT correlation looked up at the pose-induced flow, a pose regressor (3 conv + 2 FC) on the GRU state plus supervised flow, L = sum gamma^(N-k)(L_pose + alpha L_flow); Table 5 YCB-V ADD 0.1d: PnP 61.9, regressor 63.6, lookup 67.6, both 70.5 | scflow/source (PDF text) |
| SCFlow2, Co-op | CVPR 2025, arXiv 2503.17731 | SCFlow2 adds a RAFT-3D Dense-SE3 layer on RGB-D; Co-op cross-attention flow plus probability into a differentiable PnP; both flow plus pose loss | scflow2/, coop/ (read by an agent) |
| ReCoVEr | arXiv 2510.13317 | flow nets lean less on the cost volume when a context branch gives an initial estimate; no cost volume from the start is far worse, cutting it late costs little (tab:cost_fade) | nocostvol/source |
| GenFlow | arXiv 2403.11510 | 6D pose refiner on a crop around the object, 224 / 256; flow plus confidence into a differentiable PnP, L_flow plus L_pose; table:ablation_genflow BOP AR flow plus RANSAC-PnP 66.3, with pose loss through the solver 69.8, full 70.7 | genflow/ |
| DETR3D, MUTR3D, PF-Track, StreamPETR, Sparse4Dv3 | arXiv 2110.06922 and others | camera 3D MOT: whole image encoded once, each query samples points projected from its 3D reference (StreamPETR: global attention) | detr3d/, mutr3d/, pftrack/, streampetr/, sparse4dv3/ |

Sparse point-track heads, read on 18 Dec 2026 for a light head of a few query points on a pretrained multi-frame backbone (searches.md, "Search: sparse point-track heads on a feature map").

| model | paper | query feature; head; output | speed | summary |
| --- | --- | --- | --- | --- |
| Fast Spatial Tracking (VGGTracker) | CVPR 2026, no arXiv | Pi3 features bilinear at the query from layers 4, 11, 17, FFN; dual-branch decoder (global cross-attention to all frames, frame branch to its own frame, track self-attention), width 768, one pass, no correlation; 2D by TAPNext-style bin classification, 3D xyz in log-depth, visibility; backbone frozen in the baseline, then tuned at low LR | 26.1 ms backbone + 2.2 ms decoder per frame, 50 tracks x 150 frames at 512x294 | fst/ |
| D4RT | arXiv 2512.08924 | Fourier(u,v) + time embeddings + 9x9 RGB patch; 8 cross-attention layers, no self-attention between queries, one pass; 3D point, visibility | tab:fps A100, whole model: 550 tracks 60 FPS, 3,890 tracks 10 FPS; RGB patch: Sintel ATE 0.173 to 0.091 | d4rt/ |
| ARROW | arXiv 2610.01314 | 9x9 RGB crop + Fourier(u,v) + camera ID tokens; 8 cross-attention layers on DA3-Giant tokens, width 1280; 3D, (u,v), visibility | tab:ablation-paper-design: sampled patch feature as query instead of RGB crop -1.39 APD average (ADT -0.59), "converges faster initially" | arrow/ |
| VGGM-Nexus | arXiv 2612.22103 | sampled coarsest feature, camera tokens by AdaLN; attends only to the target frame, grows a 15x15 point patch per query; 3D | 230K points over 64 frames in 4.3 s, 966 T FLOPs with the encoder | vggm_nexus/ |
| Aion, 4RROW | arXiv 2612.15409, 2612.01686 | D4RT-style query (RGB patch, Fourier, time), 8 cross-attention blocks; Aion RoPE in (t, u, v) helps (tab:architecture_ablation) | not given | aion/, 4rrow/ |
| VGGT track head | arXiv 2503.11651 | bilinear sample of the DPT track features, then CoTracker2 correlation and attention; 2D + visibility | not given; VGGT features lift CoTracker DAVIS AJ 61.8 to 64.7 | vggt/ |
| TAPNext | arXiv 2504.05579 | query token is the positional embedding of (x, y), no sampled feature; joined to the image tokens in each ViT block, SSM over time, one pass; 256-bin classification + Huber (regression head alone 55.0 to 44.7 AJ) | tab:speed H100, 256 / 1024 points: 197 / 187 FPS, 5 ms latency | tapnext/ |
| Track-On, Track-On2 | arXiv 2501.18487, 2509.19115 | bilinear at the query; 3-layer decoder to frame and memory, patch classification, re-rank, 3-layer offset head, one pass per frame; 2D + visibility | Track-On2 A100: over 35 FPS at 64 to 256 points, about 20 FPS at 1024; no offset head -5.7 AJ | track_on/, track_on2/ |
| LocoTrack | arXiv 2407.15420 | bilinear at 3 levels; global correlation then 4 iterations of 7x7x7x7 local 4D correlation, 3 transformer layers; 2D + occlusion; offline | RTX 3090, 24 frames: 7,244 points/s (S), CoTracker 1,147 | locotrack/ |
| CoTracker3 | arXiv 2410.11831 | bilinear at 4 levels; 7x7 correlation, 3+3-layer updater, 4 to 6 iterations; 2D + visibility | TAPNext tab:speed: 102 FPS, 80 ms latency at 256 points | cotracker3/ |
| TAPIP3D | arXiv 2504.14717 | kNN 3D correlation, CoTracker3 updater, 6 iterations; 3D | | tapip3d/ |
| AllTracker | arXiv 2506.07310 | dense: low-res correlation, 4 shared refinement iterations, 3 blocks; 2D + visibility | 57.9 FPS at 512 (realtime setting) | alltracker/ |
| CoWTracker (Pi4's head) | arXiv 2602.04877 | dense, every pixel of the query frame; warp + video ViT, 5 iterations, no correlation | H100 336x560: 0.17 s tracker for 10 frames; iterations 71.4 to 78.0 DAVIS | cowtracker/ |

Training guides (how to run design-stage runs against the final run):

| guide | source | point | summary |
| --- | --- | --- | --- |
| Smol Training Playbook | HF 2025 | ablations change one thing; WSD keeps the LR constant so runs can be compared mid-run, decay only at the end | smol_playbook/ |
| Deep Learning Tuning Playbook | Google 2023 | constant LR in the starting configuration, decay in the final run; clip at about the 90th percentile of logged gradient norms | tuning_playbook/ |
| A Recipe for Training Neural Networks | Karpathy 2019 | overfit one fixed batch with augmentation off; check the loss at init; constant LR, decay tuned at the very end | karpathy_recipe/ |
| Full Stack Deep Learning, lecture 7, troubleshooting | FSDL 2021 | overfit a single batch: error swings, lower the rate; error stays flat, raise it and drop regularisation; normalise inputs | fullstackdeeplearning.com/spring2021/lecture-7 |

Which training settings of the models above belong to which runs (per the three guides):

| setting | design-stage runs | final run only |
| --- | --- | --- |
| LR after warmup | constant (TAPIP3D, FoundationPose) | decay: cosine (SAM 2), OneCycle (CoTracker3), linear (YOLO26), step (D-FINE, MOTR, MOTIP) |
| EMA of the weights | | YOLO26, D-FINE |
| gradient clip | yes, at about the 90th percentile of our own logged norms (not the value copied from SAM 2, MOTR or D-FINE, which use 0.1 with their own LR) | same |
| loss weights (L1 5, GIoU 2) | yes, they are part of the design | |
| gradient cut between windows (CoTracker3, TAPIP3D), reference detached (DETR, MOTR) | yes, part of the design | |
| clip-length curriculum (MOTR) | yes, if long clips do not train | |
| augmentation, weight decay | off for the one-clip overfit; on for the design-stage runs on many clips | tuned |
| long schedules, large batch on many GPUs, hyperparameter search | | yes |

### How the code of close projects is trained, against one answer per patch (27 Dec 2026)

Read in the official code only; nothing run.

| Code | Steps | Rate | Answer refined layer by layer | Loss on every layer |
|---|---|---|---|---|
| OpenD4RT (configs/train_effective.yaml, model_effective.yaml) | paper's ablations 300K of 16 clips; this file is only the last 30K at 4e-6 | warm-up 500, cosine | no, 8 layers, one answer | no |
| DINO (config/DINO/DINO_4scale.py) | 12 epochs of COCO, about 90K of 16 | 1e-4, a tenth for the last epoch, clip .1 | yes, each layer adds to the last box, detached (models/dino/deformable_transformer.py 730-753) | yes |
| DEIM (configs/base/deim.yml, deim_dfine/deim_hgnetv2_s_coco.yml) | 132 epochs of COCO, batch 32 | warm-up 2,000, flat to half, then cosine | yes (engine/deim/dfine_decoder.py 366-394) | yes, and on noised true boxes (deim_criterion.py 323, 383) |
| QuadricFormer (read earlier) | not noted | not noted | yes, 4 layers, bounded | last two layers |
| FLM-Occ (configs/scannet.py) | 30K of 32 | 5e-4, warm-up 1,000, cosine | yes, 4 layers, step scaled by .01 at the start | last layer only |
| SuperDec (configs/train.yaml) | 1,000 epochs of ShapeNet, batch 32 | 4e-4, OneCycle | no, 3 layers | no |
| VoteNet (train.py) | 180 epochs, batch 8 | 1e-3, a tenth at 80, 120, 160 | no | votes graded for every seed on a body (models/loss_helper.py) |
| YOLO26 (cfg/default.yaml) | 100 epochs, batch 16, summed to 64 | 3 epochs warm-up, falls to 1% | no | no; many cells per box and one cell per box, the many's weight falls .8 to .1 (utils/loss.py E2ELoss) |

Read as: all that answer in 3D or in boxes see their training set 12 to 1,000 times over tens of thousands of steps. Refining is common to those with free queries, whose place starts as a guess. D4RT, SuperDec and VoteNet do without it.

## Test sets and benchmarks

| name | date | what it is | trust | verdict | link |
| --- | --- | --- | --- | --- | --- |
| TAPVid-MV | 2026-09 | multi-view tracking, 50 Waymo scenes | arXiv | street option | 2609.01899 |
| PointMotionBench | 2026-06 | 742 real clips, 3D forecasting | AI2 | forecasting test | 2606.18558 |
| YCB-MultiTrack | 2026-04 | real RGB-D, objects leave and re-enter view | arXiv | hidden-object test | 2604.10415 |
| IRIS | 2026-03 | 240 real lab videos with physical properties | arXiv | properties test | 2603.16432 |
| WorldBench | 2026-01 | Kubric clips for world models on physics | not read | maybe later | 2601.21282 |
| Physics-IQ, Physics-IQ Verified | 2025-26 | 396 real clips, still camera | Google | needs a renderer | - |
| TAPVid-3D | 2024-07 | ADT, DriveTrack, PStudio 3D tracks; AJ, APD, OA after one median scale per clip; minival 150 clips, full 4,419 | DeepMind, NeurIPS 2024; in 6 of 8 papers read | our standard test | 2407.05921, tapnet/ (clone only) |
| WorldTrack | 2025 | world-frame tracking on ADT, PStudio, PointOdyssey, Dynamic Replica; first 64 or 84 frames, first-frame queries | St4RTrack's; in 3 of 8 papers read | second benchmark; its numbers (55 to 94) are not TAPVid-3D's | - |
| ADT, Aria Digital Twin | 2023-06 | real Aria video, mocap poses, scanned meshes | Meta, ICCV 2023 | our real test | 2306.06362, adt/ |
| DAIR articulated tosses | 2023 | 500+ real tosses | not read | engine test | 2310.12054 |
| ContactNets cube tosses | 2020 | 570 real tosses, 148 Hz | DAIR Lab | first engine test | DAIRLab/contact-nets |
| Physics 101 | 2016 | 17,408 clips, measured mass | BMVC 2016 | mass from video | - |
| Push data | 2016 | planar pushes with poses | IROS 2016 | not read | - |
| Sintel, Bonn, KITTI, TUM, ScanNet | - | video depth and camera | standard | recognised parts | - |

## Numbers to beat

- Kubric3D, true depth (DELTA Table 3), APD3D: DELTA 88.6, DOT-3D 77.5, SpatialTracker 51.6.
- TAPVid-3D, estimated depth, official thresholds, one median scale per clip, visible points. Each line is one protocol; lines are not one ranking (searches.md, 11 Dec 2026).
  - Full split, full length, VGGT-Omega geometry (SparTrack3D Table 1), AJ / APD: SparTrack3D 28.2 / 38.1 (ADT 41.6 / 51.9), TAPIP3D 25.8 / 36.1 (ADT 37.2 / 48.5), TrackEverything 25.4 / 34.9, CoTracker3 24.3 / 34.0.
  - Full split, full length, each method's own or MegaSaM geometry (papers' own numbers, gathered in WASO's table): WASO 23.2 / 33.0 (ADT 29.9 / 40.0), SpatialTrackerV2 21.2 / 31.0 (ADT 24.6 / 34.7), TAPIP3D + MegaSaM 18.8 / 27.4 (ADT 23.5 / 32.8), DELTA + UniDepth 13.1 / 20.6.
  - Minival, no true intrinsics (ARROW's table): ARROW 24.8 / 34.1 (ADT 36.0 / 47.3), D4RT on 48 frames 21.2 / 28.3. Minival, WASO 22.3 / 31.8.
  - Full length, RGB only (Aion's table, ADT): Aion 42.3 / 52.8, CoTracker3 + VGGT-Omega 28.6 / 38.9.
- 4D reconstruction on Kubric (dense, Sim(3)-aligned, favours them): 4RC 85.44, V-DPM 71.12, TraceAnything 59.98, St4RTrack 50.65.
- Hidden points, TAPVid-3D full split, VGGT-Omega, APD on hidden point-frames: SparTrack3D 23.2 (ADT 28.6), TrackEverything 21.1, TAPIP3D 18.4 (ADT 21.9). Tables in spartrack3d/summary.md.

## Which eyes to read shape from: video, image or geometry models (27 Dec 2026)

### What the 4D models start from

WorldTrack is the average APD over its four datasets, moving points, median scale, worked out from ARROW's tab:worldtrack-paper-ready, so one protocol. Other numbers name their own table and do not compare across rows. "Geometry" means a model already taught 3D from pictures and video (VGGT, DA3, Pi3), whose eyes themselves began as DINO, an image model.

| work | starting weights of its eyes | where time is mixed | eyes trained along? | place on tracking |
| --- | --- | --- | --- | --- |
| ARROW 2610.01314 | geometry: DA3-Giant | inside the eyes (alternating frame and global attention) | yes, after 4000 frozen steps; kept frozen costs 8.71 APD | WorldTrack 88.6, 1st |
| UniQuery4R 2608.17283 | geometry: own model, itself begun from DA3-Giant | inside the eyes | yes, at a tenth of the rate | WorldTrack 85.6, 2nd |
| OmniX 2607.10840 | built on geometry models (cites VGGT, WorldMirror, DA3); exact weights not found in the TeX | inside the eyes, time stamps added | not found | WorldTrack 78.7 |
| SM4RT 2607.22534 | geometry: DA3, DINOv2 eyes | inside the eyes, then 4 motion layers | frozen in stage 1 | WorldTrack 78.4 |
| V-DPM 2601.09499 | geometry: VGGT (abstract) | not read | not read | WorldTrack 78.3 |
| D4RT 2512.08924 | video: VideoMAE | inside the eyes | yes | OpenD4RT, the unofficial copy, WorldTrack 76.0; D4RT itself TAPVid-3D AJ 21.2 (4RROW's table) |
| 4RC 2602.10094 | geometry: DA3 ViT-G | inside the eyes | yes | WorldTrack 75.0 |
| Track4World 2603.02573 | geometry: DA3 (Pi3 and MoGe also tried) | inside the eyes, then a motion module | some layers, for geometry; frozen while motion is taught | WorldTrack 75.0 |
| Memor 2612.38632 | image: DINOv3, then taught geometry on its own data | inside (frame, then global attention in each block) | trained for geometry, then frozen for tracking | WorldTrack 84.3 in its own table, SM4RT 77.1 there; ARROW not in it |
| 4RROW 2612.01686 | image: DINOv3, given global attention over frames | inside the eyes | yes | TAPVid-3D AJ 22.5, D4RT 21.2 |
| Pi4 2611.23144 | image: DINOv3 | in the looped decoder after the eyes | yes, at a small rate; all frozen while motion is taught | ADT APD 72.9, ARROW 78.0 (Track4World protocol) |
| Aion 2612.15409 | geometry: VGGT-Omega | inside the eyes | yes, at a tenth of the rate | TAPVid-3D full length, ADT AJ 42.3, 1st of its table; D4RT 24.0 quoted |
| SparTrack3D | geometry: VGGT-Omega | inside the eyes, then its tracker | frozen | TAPVid-3D with VGGT-Omega geometry, ADT AJ 41.6, TAPIP3D 37.2 |
| MoSE3 2610.03716 | geometry: Pi3 | in the decoder after the eyes | frozen; a tracking branch copied from Pi3 is trained | not in ARROW's table |
| Flow4RT 2611.40995 | 4D: 4RC's weights, so DA3 | inside the eyes, then motion blocks | not checked | says best average APD on WorldTrack in its own table |
| Point4D 2609.09145 | geometry: DA3 | inside the eyes | yes, at a tenth of the rate | WorldTrack 73.4 |
| 4DAnything 2612.02443 | shape: SAM 3D | in the shape model, not the eyes: the second half of its layers alternate within and across frames | eyes not checked | no tracking score |

Same model, only the start changed:

| test | result |
| --- | --- |
| UniQuery4R tab:supp_backbone_init, WorldTrack moving APD | VGGT-Omega 80.9, DA3-Giant 81.3, own geometry model 83.6 |
| Track4World tab:diff_found, 3D tracking, two columns | MoGe (one image) 54.5, 51.4; Pi3 57.3, 54.2; DA3 57.1, 54.7 |
| SparTrack3D tab:abl_backbone, frozen, BEHAVIOR-1K, true geometry, AJ visible / hidden | VGGT-Omega 34.9 / 14.9; DA3 33.5 / 12.1 |
| PhyState tables/kubric_tokenizer.tex, trained along, APD / rigidity | OpenD4RT 66.9 / 66.6, V-JEPA 2.1 66.1 / 62.7, DINOv3 66.0 / 61.0, VGGT-Omega 66.0 / 63.1 |

What it says: of these, only D4RT and its copy start from video weights. The rest start from an image model or a geometry model grown from one, and nearly all then let frames look at each other inside the eyes. PhyState is the only test found of video against image start on tracking: equal on APD once trained; on rigidity V-JEPA 2.1 is ahead of DINOv3 by 1.7, and OpenD4RT by 5.6, but OpenD4RT was already taught 4D. None of the 4D leaders ran it.

### Probes and fair tests

Answer: once the eyes are trained on the task, which one you start from matters little; training them matters much. Nobody has tested whole solids or unseen backs. Details in phystate/ and video_probe3d/; the others were read in part, numbers only.

| Paper | What it measured | Result |
|---|---|---|
| PhyState, 2612.28870 | five encoders, same reader, tracks on Kubric | frozen 54.3 to 57.3 APD, tuned 66.0 to 66.9 (without the VAE) |
| ARROW, 2610.01314 | DA3 start, frozen against trained | frozen 8.71 APD worse on average |
| D4RT, 2512.08924 | VideoMAE start against random weights | camera turn error .245 against 1.126 |
| 4RROW, 2612.01686 | DINOv3 made a video model against VideoMAEv2 | instance masks 63.8 against 56.2 AP; not shape |
| Probe of video models, 2512.19949 | frozen, whole-scene points | geometry and large video generators lead, V-JEPA next, DINOv2 last |
| V-JEPA 2.1, 2603.14482 | frozen, linear depth on NYU, RMSE | ViT-L .336 (distilled), DINOv3 H+ .352, V-JEPA 2 g .642. Code and weights MIT; 384 px; two frames a note |
| MuM, 2511.17309 | frozen ViT-L, surface normals on NYU | DINOv3 best, 60.4% within 11.25 degrees |
| Probe3D, 2404.08636 | frozen, surface normals on NYU, within 11.25 degrees | DINOv2 L 64.1, Stable Diffusion 58.3, SAM L 52.0, MiDaS (taught depth) 49.6, SigLIP L 31.7, CLIP L 28.1 |
| Feat2GS, 2412.09606 | geometry read from frozen features | taught point maps (DUSt3R, MASt3R) far better than taught depth (MiDaS) at the same size |

## Keeping a pose steady over many frames (27 Dec 2026)

Question: how the leaders that say a motion for many frames in one pass keep it from jiggling. No paper read tests "one pose plus a change per frame" against "a pose per frame" alone, for rigid shapes in one pass.

| work | how it says motion | loss on the change | tested with and without |
|---|---|---|---|
| UniQuery4R, uniquery4r/ | change from the source time, as a direction and a size (at least 0) | change against the true change in log scale, moving (over 2 cm) and still points averaged apart (0.85 / 0.15), and still points' size pulled to 0 | direction and size against plain x, y, z: flow EPE 0.0794 to 0.0663, within 10 cm 73.71 to 76.48 (tab:ablation). The pull on still points alone: not tested |
| SM4RT, sm4rt/ | position said once at the source frame, plus a few shared rigid motions, one twist per frame | change from the source frame against the true one; background against 0, weighted down, apart from the moving part | not tested: its ablations are the backbone, injection and data |
| MoSE3, mose3/ | rigid motion from the query frame to each frame | step between neighbouring frames against the true step, never towards no motion; weight 2.0 (appendix) | the step loss: not tested. The rigid-motion loss: HO3D turn error 25.53 degrees with everything, 43.28 without it |
| Pi3, Pi4 | a camera per frame, no reference frame | relative pose over all pairs of frames against the true one | not tested alone |
| MoCA4D, moca4d/ | a box per frame, plus the change between neighbours said apart, then fused | the change | on still objects the said change is worse than saying "did not move": ADT 0.00 to 3.22 mm and 0.003 to 0.191 degrees; AV2 1.59 to 31.67 mm. On moving ones better: ADT 24.83 to 22.41 mm (tab:real-b-errors). Fused against boxes alone, ADT: motion error 2.759 to 1.004 m/s, turn 202 to 74 degrees/s, place 1.274 to 1.212 m (tab:all-object-tracking) |
| GVHMR 2409.06662, gvhmr/ | body turn per frame in a gravity frame, velocity summed for place, and for each hand, toe and heel the chance it is still | plain error on the velocity and turn, yes/no loss on still | still joints then held in place by a step after the network, RICH: jitter 14.5 to 12.8, foot sliding 6.8 to 3.0, W-MPJPE 145.2 to 126.3. EMDB: sliding 8.3 to 3.5, jitter 16.2 to 16.5, no gain |
| PVA-Net / HTD-Refine 2605.26879, pva_net/ | network says velocity and acceleration; a fit after it makes the poses agree | | EMDB jitter: raw 96.0, a plain smoothing filter 25.1, fit without either 10.1, without acceleration 9.7, without velocity 7.9, both 6.6 (tab:ablation) |
| GravHMR, gravhmr/ | absolute place first, then the PVA-Net fit | | EMDB-2 jitter 32.1 to 8.4, sliding 7.8 to 5.2 mm, W-MPJPE 155.3 to 154.0. "integrating them accumulates drift" |
| Recall4D, recall4d/ | still points keep one averaged place | none, no training | whole method, PointOdyssey: EPE of still points out of view 1.799 to 0.433 |

What it adds up to: (1) motion as change from one reference frame is the common form; (2) the change is graded against the true change, moving and still apart, beside the absolute place; (3) saying a change does not by itself make still things still (MoCA4D), so the ones that are still at the end say still outright or hold one place; (4) steps chained frame to frame drift.

### Places of things against each other, and a loose shared place (27 Dec 2026)

Question: does marking the places of nearby things against each other, strictly, beside a loosely marked own place, beat marking each on its own. Rows are read from TeX unless marked.

| work | what is relative | with against without |
|---|---|---|
| HMOR 2008.00206 (2020), hmor/ | a loss on which of two people is nearer the camera; only wrong orders cost | 3DPW, absolute error in mm: neither 169.3, plain loss on the absolute place 158.2, order between people alone 128.3, with order inside the body too 119.6 (table:ablation) |
| 3D-RelNet 1906.02729 (2019), relnet3d/ | says place, turn and size of each thing, and of every pair; solves the two together | place, median and within 0.5 m. SUNCG: own only 0.28 m, 79.5; own and pair 0.23 m, 84.0. NYUv2, real: 0.49 m, 51.0 to 0.41 m, 60.9 (tab:gt-boxes). Pair only as an extra loss: 0.25 m, 81.9; also solved at test 0.23 m, 83.5 (tab:ablation-optimize) |
| MonoPair 2003.00504 (2020), monopair/ | distance of neighbour cars, solved with the own places after the network, each weighted by its said doubt | KITTI car AP3D moderate: 7.81; doubt said on the own place 11.42; pairs too 12.30 |
| ARCTIC 2204.13662 (2023), arctic/ | a loss that touching points of hand and thing keep their true gap | hand to thing place 45.6 to 37.6 mm, hand to hand 53.1 to 50.1; the hand's own pose 23.0 to 23.1 (tab:ablate_cdev) |
| MA-HMR 2511.13282 (Nov 2025), ma_hmr/ | gap in depth of two people under 1 m apart, log(1 + error), beside the absolute depth loss | body error, not place: Hi4D 61.7 to 60.2, 3DPW 63.1 to 62.9 mm (tab:ablation_mahmr) |
| MessyKitchens 2603.16868 (Mar 2026), messykitchens/ | SAM 3D's things look at each other and are re-placed; true places taken after one scene-wide fit of turn, place and size | scene IoU 0.431 to 0.472, right contacts F1 55.8 to 66.1. The attention and the fit are not tested apart from the retraining |
| SceneGen 2508.15769 (2025), scenegen/ | place against one chosen thing, error divided by the scene's size; overlap loss | neither loss tested; swapping the things' look at each other for a look at itself is worse on every score |
| part_generalize 2012.02493 (2020) | a part against its neighbour | L1 chair 0.035 to 0.023, table 0.080 to 0.038 |

Splitting the shared error from the small ones: for things we found no work that tests it in the loss. SceneGen divides by the scene's size, MessyKitchens removes one scene-wide fit from the true places, neither tested. The nearest are MonoPair's said doubt (+3.61 AP, more than the pairs' +0.88) and, for pixels, MoGe's local loss (7.47 to 7.16).

Against, or no gain:
- HO4RT: neighbours' motion helps on data like its training (40.9 to 39.1 mm) and nothing on ADT, never trained on (129.3 to 129.3).
- 3D-RelNet and MonoPair: the pairs are also used to compute the answer. As a loss alone the pairs gave a part of the gain, and the 0.28 to 0.25 m step also changes the network.
- ARCTIC: the gap gets better, the own pose does not.
- Chained steps drift (GravHMR), and a said change is worse than "did not move" on still things (MoCA4D), both above.
- Search snippets only, tables not read: ShapeGraFormer, no tangible gain from an extra contact term; 2312.16425, an overlap-only loss lowers accuracy; 2605.14462, contact refinement cuts overlap 0.097 to 0.013 with no real change in accuracy; Pano3DComposer 2603.05908, a surface loss with no direct loss on the pose does not learn the pose.
- Not found: a work where a pair loss beside an own-place loss made the own place worse; the full recipe (loose place, strict change, strict neighbours) tested in one pass.

In people:
- Depth from two eyes: telling which of two lines is nearer against how far one line is. The absolute threshold is worse by almost ten times (2138 arcsec on average), and eye-turning noise (225 arcsec) is too small to explain it. The authors' reading: we have no conscious readout of absolute disparity. Chopin, Levi, Knill, Bavelier 2016, J. Vision 16(8):2, 19 people.
- Motion: smallest shift seen about 1.5 arcmin in an empty field, down to 0.3 with a still ring around it, 5 times finer. Legge and Campbell 1981, abstract only. They say it is from a sense of motion rather than of position.

What it adds up to: the direction is supported, by old works most of all. A relative mark between neighbours made places better in every test where the data was like the training; it was never tested in place of an own-place mark for things in metres, and the gain is larger when the relative numbers also help compute the answer.

### Small things: how the leaders get them right (28 Dec 2026)

Asked because the model misses small shapes even on the scene it trains on. Small AP is COCO's, in 2D, unless said.

| What | Who | Their own test | Small | Large |
|---|---|---|---|---|
| Place and size loss divided by the box's own last size, size in log | Plain DETR (2308.01904), main ablation table | +2.2 AP | 31.3 to 34.2 (26.9 to 30.7 without the next row) | 63.0 to 65.5 (59.1 to 58.4) |
| Plain attention over one level of notes, told where each patch lies from the corners of the last box | Plain DETR, same table | 37.2 to 46.1 AP | 17.8 to 27.2 | 55.6 to 64.9 |
| The same, told the centre only | Plain DETR | 48.0 against 50.9 with the corners | | |
| Box refined after each layer | Deformable DETR, table 1 | 43.8 to 45.4 | 26.4 to 26.8 | 58.0 to 61.7 |
| Loss on every layer, answer read at each | DETR3D, 3D | layer 0 to 5: mAP .302 to .346, place miss .855 to .773 m, nearly all by layer 2 | not split | |
| Several levels of notes | Deformable DETR, table 2 | 39.7 to 41.4 | 21.2 to 24.1 | 56.0 to 56.1 |
| Fine paths beside a ViT (picture convolutions and a finer level) | TinyFormer (2605.25046), component table | 57.13 to 58.50 | 38.50 to 40.94 | 75.62 to 76.55 |
| Picture 480 to 960 | Boxer (2604.05212), 3D, true 2D boxes given | .466 to .518 and .395 to .412 mAP | not split | |
| Several layers of a frozen VGGT, 3D | VGGT-Det (2603.00912) | not tested alone in what we read | | |
| Corner loss in place of a loss per number, 3D | MonoDIS (1905.12365), KITTI table | 1.3 to 3.9 AP easy; each group of numbers graded alone: 4.1 | not split | |

- Plain DETR's reason for the first row: without it small ones are hard "due to the large objects dominating the loss computation". The gain is for the step and the loss together, both measured by the last layer's box.
- Map-Det3D (2608.12179), closest to us (feed-forward 3D notes into a decoder that says boxes): four levels of notes, layer by layer refining, log depth, corner loss split into sideways, depth, size and turn. None of these four tested alone.
- 3D-MOOD (2507.23567) counts a hit when the centre is within .5 to 1 of the true box's radius, since overlap is too strict for small and thin things. It is a score, not a loss.
- Boxer splits by size (under .01, to .1, over .1 cubic metre): most of its gain over CuTR is on the small ones; which part of it does that is not said.
- Practising small things more often: no 3D test found in what we read.
- Not found: a 3D test of a depth loss measured against the thing's own size, split by size.

## One connected shape as one list of numbers (27 Dec 2026)

Question: how one connected shape of any form is best written as one list of numbers a network can say from video in one pass, with place and turn apart.

The families:

| Family | Numbers per shape | Sharp edges and thin things | Trained | Weights, licence |
|---|---|---|---|---|
| Few knobs (SuperFrustum) SuperFit 2512.09201 | 8 a piece, about 24 pieces for a whole thing | IoU 88.7 with about 24 pieces; the same fitter with boxes 82.3, superquadrics 76.5 | nothing to train | |
| Waves on a ball, many centres: SHARC 2604.01894, sharc/ | 46 to 118 centres, bands up to 64 (about 4,000 numbers a centre, our count) | "can struggle to represent extremely thin, sheet-like surfaces"; a plain chair takes 68 centres | fitted per shape, about 10 s | MIT code |
| MASH 2504.09149, mash/ | 200 to 400 centres | seams between centres | fitted per shape, 80 to 400 s | no code found |
| Waves along the view ray: FOF-X 2412.05961 | a few numbers per pixel | stair steps, needs a fix after | once, people only | per-pixel geometry, so not for us |
| Wavelets: WaLa 2411.08017 | 6,912 | IoU .955 to .960 | once | weights out, licence not checked |
| Learned code, short: ZipTok3D 2609.01740, ziptok3d/ | 32 (1 token) to 128 | IoU 75.2 with 1 token, 75.3 with 4; VecSet with 512 tokens 71.5. What is left wrong: small bumps, thin supports | once | code, no licence shown, no weights |
| COD-VAE 2503.08737, cod_vae/ | 2,048 (64 tokens) | Objaverse IoU 79.9; VecSet needs 1,024 tokens for 79.8 | once | code, no licence shown, ShapeNet weights only |
| Learned code, long: Hunyuan3D-2mini, TripoSG, Dora, TRELLIS.2 | 32,768 to 131,072 | the best detail | once | see "Which shape autoencoder holds each object's code" |
| Simple shape plus a learned rest: DualSDF 2004.02869 | knobs plus a code | old; no strong 2025 or 2026 work found | once | |
| Deformed template | one mesh plus moves | no change of holes; no strong 2025 or 2026 work found | per kind of thing | |

IoU numbers of different papers are on different sets; compare only inside one row.

Said in one pass from pictures:

| Work | Says | Loss | How well |
|---|---|---|---|
| SDFer 2612.07916, sdfer/ | three feature planes and a tiny shared net giving the signed distance | distance cut at 0.1 (only the truth cut), slope one, normal | 50 unseen GSO things: F@0.01 .550, TRELLIS .335, SAM3D .327; 0.11 s. One thing, scaled to unit size, untextured renders only |
| Fus3D 2603.25827, fus3d/ | one signed distance grid, single things only (corrected 28 Dec) | | under 3 s; plausible where unseen, over-smoothed, no separate shapes |
| I2CD 2610.03453, i2cd/ | up to 12 convex pieces | inside or outside, both classes weighed the same | IoU 65.7, Hunyuan3D cut by CoACD 62.8; 0.51 s; code not out |
| DinoComplete 2605.26949 | a 32^3 grid from a partial one | | unseen ShapeNet kinds IoU 71.1, generators 67.5 to 70.1 |

No 2025 or 2026 work found that says a code of any form plus a pose per query or per patch on scenes in one pass. Nearest are old: ShAPO 2207.13691 (RGB-D, known kinds, refined after), PriSMONet 2010.04030 (made-up planes). SDFer's network from picture notes to planes kept frozen (its picture network is frozen in every row) halves its score (F .563 to .264, on 8K objects), and its inside/outside loss scored .119.

The unseen back: one pass gives the average back. Humt 2511.11074: on ShapeNet one pass is as good as diffusion (CD 0.1178 against 0.1217); on unseen Kinect scans it is worse (F1 46.0 against 52.9). A signed distance always closes.

Remembering shapes: networks lean on known shapes when the training shapes fall in groups and all face one way (2111.15158, 2006.07752, both old). LRM-Zero, trained on made-up things only, loses little on real ones (GSO 31.62 against 33.23 dB), worse on unseen parts. With 1 token LoST 2603.17995 says a likely similar thing, not the exact one. Not found: a signed-distance code trained only on made-up shapes and tested on real ones.

Played in MuJoCo (its docs, 4.2.0): an ordinary mesh is hit as its convex hull; the same mesh with type sdf keeps its hollows, through an octree made once at compile. The docs still call convex pieces "both faster and more stable". Cutting: CoACD about 20 s a mesh, CuACD 2609.28731 0.23 s on a GPU. No measured cost of sdf against convex pieces found.

People: one connected even region is taken first and parts after (Palmer and Rock 1994, contested by Kimchi 1998 and Han 1999). The skeleton of the whole shape predicts judged likeness better than its parts (Ayzenberg and Lourenco 2019). Parts cut at hollows are also found early and fast (Hoffman and Richards; Xu and Singh 2002). So the user's view has good support, though parts follow at once.

### Patches saying one shape together, its reader and its frame (27 Dec 2026)

How patches come to one answer per thing, the count not known:

| Work | What was compared | Result |
|---|---|---|
| Entity3R 2611.35909, entity3r/ | same data and backbone: queries with one-to-one matching against tags then clustering | 71.2 against 62.6 (VIPSeg), 40.3 against 31.1 (Waymo). Backbone frozen 63.3 and 35.1. Queries after the backbone 71.2, inside it 64.8 |
| SegVGGT 2603.19926 | 400 queries, backbone tuned or frozen | mAP 31.9 against 23.4 |
| FAST3DIS 2603.25993 | 80 queries against IGGT's clustering | AP25 31.6 / 28.7 ScanNet, 14.7 / 10.0 ScanNet++, 30.3 / 15.2 Replica (whole systems) |
| CoLa3D 2611.03533, cola3d/ | whole scene in one code, each query picks its cells (a cell may be in several), one shared reader | thing CD / IoU .0318 / .691; no push apart .0353 / .670; one owner per cell .0394 / .657 |
| When Slots Compete 2603.11246 | slots that overlap merged while training, only at the end, never | VOC mBO 47.8, 46.0, 44.0; MOVi-C 48.4, 44.5, 42.4 |

How it fails. Said twice: several queries claim one thing, worse with no class names, since names help pull touching things apart (FAST3DIS, shown in pictures only); a penalty on overlap warmed up then eased off cured it, held high it left gaps between neighbours. CoLa3D pushes queries apart and still fuses those over 0.5 IoU at the end. Merged: clustering takes small things into their support and joins touching alike things (FAST3DIS); queries still merge different buildings (Entity3R) and thin or tightly packed things sharing one coarse cell (CoLa3D). Missed: anything past the query count.

The reader and what is graded:

| Work | Test | Result |
|---|---|---|
| Make-It-Poseable 2512.16767, make_it_poseable/ | reader trained first and frozen; posing a given shape, not from pictures; code is a set of tokens | distance error: not tuned .0186, code graded .0182, distances graded .0402, code graded with the true tokens lined up to the same anchor points .0159 |
| Humt 2511.11074, humt_completion/ | one pass from a depth picture, all trained together on the geometry, against diffusion on a reader trained first | ShapeNet CD .118 against .122; unseen Kinect scans F1 46.0 against 52.9 |
| SDFer 2612.07916, sdfer/ | from a picture, trained together, distances only | works in one pass; no test of a frozen reader |

Make-It-Poseable's reason for the collapse is that the tokens have no order, so many codes read as one shape and the pull averages them. One single list has no such order; that is our reading, not tested there.

The frame:

| Work | Test | Result |
|---|---|---|
| Shin 1804.06032 (old) | voxel IoU, as seen against standard position | known shape .714 / .902, new shape .570 / .474, new kind .517 / .309 |
| SDFNet 2006.07752 (old) | unseen kinds, any turn, CD and F | as seen .042 / .515, standard .141 / .23 |
| Coarse3D 2610.41231, coarse3d/ | upright by gravity with the first view as the front, against standard position | IoU .559 against .465, CD .0104 against .0117, turn error 3.42 against 5.88 degrees |

Coarse3D's reason: up is mostly right in 3D data, the front differs by who made it. Pixal3D 2605.10922 and Pose-Aware Diffusion 2605.00345 write the shape as seen for the same reason, with no clean test. AnyCo 2612.34247 keeps the seen turn and beats SAM 3D and ShapeR (whole systems). A standard position does better on shapes already seen: it helps remembering.

Not found: a 2025 or 2026 test from pictures of a frozen reader against one trained together, or of code against distances graded; a 2025 or 2026 frame test split by known and unnamed things; a one-pass scene model that says one shape code per query and is graded on shape (CoLa3D is graded on its masks only).

### A proven reader to take over from plain DeepSDF (27 Dec 2026)

The one to copy is the global reader of Compact-SDF (2511.14539, AAAI 2026, code eoozbq/Compact-SDF, Apache 2.0): one list per shape, a true signed distance, about 2M numbers. Its second reader, with a 129^3 grid shared by all shapes (about 275M numbers, our count), is left out: on 100 chairs both together give CD 4.05, the global one alone 4.29, the grid alone 14.6.

| Work | List | Gives | Why or why not |
|---|---|---|---|
| Compact-SDF 2511.14539, compact_sdf/ | one of 256, fitted per shape | signed distance | ShapeNet CD 7.03 (DeepSDF) to .607, chairs 8.63 to .898, lamps 14.63 to .517, whole system with the grid. List of 32, 64, 128 on 100 shapes: .410, .397, .409 |
| ZipTok3D 2609.01740, ziptok3d/ | 1 to 4 of 32 | inside or outside | transformer over three planes, up to 6 passes, 500K shapes, no licence |
| COD-VAE 2503.08737, cod_vae/ | 64 of 32 | inside or outside | same family, no licence |
| SharpNet 2601.19683 | none, one network a shape | signed distance | must be told where the edges are |
| Metric-Phase Fields 2605.25503 | none, one network a shape | signed distance | made for thin sheets from points; without its inside/outside part CD 1.99 to 10.68 |
| BladeSDF 2601.13445 | one of 256 | signed distance | still plain DeepSDF in 2026 |

What was learned since DeepSDF:

| Change | Gain | From |
|---|---|---|
| waves on the spots | mean CD, sine network, 100 shapes .2056 to .1284; 1,000 shapes .1541 to .0493 (DeepSDF .2076 and .1037) | opt_inr 2410.12725, table 4.2 |
| sine network alone | none: 1,000 shapes .1541, worse than DeepSDF's .1037; touchy settings | same |
| spots packed near the surface plus a thin spread | CD .401, against even grids 128^3 .890, 64^3 13.1 | Compact-SDF |
| more spots on edges over 30 degrees, with a second attention | hardest shapes F(.005) 79.2 to 87.5, edge normal error 2.21 to 1.58; easy ones 96.0 to 97.0 | Dora 2412.17808; the two not separated, and the spots go into an encoder |
| true normal and slope of one in the loss | F .563; no normal .309, no slope .321, inside/outside loss .119 | SDFer 2612.07916 |
| list cut in tokens and read by attention, not joined to the spot | same list length 128: 24.4 to 31.3 dB on pictures; 512: 20.1 to 24.1 on chairs as radiance | 2209.10684, tables 1 and 3; no distance test |
| several passes | one list of 32 gives IoU 75.2, the later passes mostly sharpen thin parts | ZipTok3D; inside/outside only |

Not found: thin parts measured on their own with one short list; joining, shifting and attention compared for a signed distance (2025, 2026).

### Making a shape's list sayable from pictures (28 Dec 2026)

- UniPR (2603.19616): a writer that sees the surface gives one code of 64 numbers; the picture side is graded on that code plus the reader's inside/outside (supplement; without the code part AP .752 to .675, ACD 1.224 to 2.947), in one pass, shape turned as the camera sees it. About 6,300 scans, randomly turned.
- LatentDreamer (2511.19512): same order, 4,096 numbers, writer and reader trained only on made-up blocks. The said code is a start, refined through the reader.
- SDFer (2612.07916): everything trained together, graded only on distances, three planes and not a short list, 100K things.
- CRISP (2412.01052, crisp_pose): distances only, no writer, 57 shapes: recalls a trained shape for an unseen one.
- Nothing found compares a fitted list with a writer's code for saying from pictures. Unseen quality against the number of shapes: see MCC below.

#### Shapes never seen, when the trained ones are learnt by heart (28 Dec 2026)

The tests of tilting and of the amount of data are old, from 2020 and 2023. The 2025 and 2026 works test only the choice of axes and the random scenes.

| what was changed | work | on things unlike the trained ones |
| --- | --- | --- |
| standard axes to the camera's axes | SDFNet 2006.07752 (2020), true depth and normals given | overlap trained .71, unseen .58 in standard axes; .77 and .74 in the camera's: the gap nearly closes |
| the thing also tilted at random, not only seen from around | same | graded on tilted things, unseen overlap .70 to .75, F .38 to .51; on upright ones nothing lost |
| trained on ABC's machine parts, tested on ShapeNet's unseen kinds | same | as good as trained on ShapeNet (.74 against .75), the hidden side too; the other way round fails (.64 against .79) |
| 4 times the things, or 4 times the kinds | MCC 2301.08247 (2023), mcc/, seen points given | F1 51.6 to 54.8, or 49.8 to 54.8: slow, and kinds count more |
| the scene in the camera's axes, then random piles of varied things added | I-Scene 2512.13683, iscene/ | F 63.2 to 68.9 to 72.4; hardly any change on scenes like the trained ones |
| the code in the camera's axes, on a short code | UniPR 2603.19616, unipr/ | easy, middle, hard .370, .330, .196 to .702, .764, .752 |
| the shape's surface first worked out in 3D, then the whole | ZeroShape 2312.14198 (2023) | F at 1% .211 to .230, 90,000 things |
| random turns while training the writer and reader | Eq-WaLa 2612.03882 | better overlap on held-out Thingi10K; the numbers are only in a picture |

- MCC turns the seen points, the asked places and the truth together by any angle at each step, and leaves the picture alone. It has no test without the turns.
- Points2Medial (2611.36442, abstract only) says a signed distance from few points of the whole surface, trained on ABC alone, and holds on Thingi10K: each place joins its near surface with the whole shape.
- Against: G3T (2605.27372, abstract only) finds upright axes easier than the camera's for point maps, since real scenes share one up. That is about scenes, not a shape's form.
- For us: turn each shape and its points together by a new random angle at every look, graded on distances so no list has to be made again; it is free, so try it before more scenes. If the gap stays, add different shapes (ABC is the tested source) rather than more scenes of the same ones. With Pi4's notes, do as MCC does with its picture: leave the notes alone and turn the points or camera lines and the answer together. This is our reading: the tests above are on one thing at a time with true depth or seen points given, or on a ready shape maker, none on frozen notes.

#### Shapes left empty, and how one-pass methods grade form (28 Dec 2026)

Few places are inside a shape (3 to 6% in these papers), so a grade averaged over places is cheap for an empty shape.

| Who | The grade as written | What they saw |
|---|---|---|
| I2CD 2610.03453 (2026), i2cd/, one picture to 12 pieces, trained head on frozen notes | inside/outside cross-entropy, inside places times (1-p)/p, p the share inside; half the places near the skin, half uniform | names it: without the weight "collapses to predicting empty space". IoU 62.2 weighted, 54.7 not; squared error 127 of 127 empty |
| SDFer 2612.07916 (2026), sdfer/, one picture to distance | (f - clamp(s, -.1, .1))^2 + .001 slope + .001 normals; 75% uniform, 25% near the skin | cutting the answer too "collapsed the output to a single constant". Without slope 8 of 100 empty. Half the places inside: no change. Weighted sign cross-entropy added on top: worse, 6 of 100 empty |
| 3D-DLP 2606.19451 (2026), voxels | cross-entropy, inside times (1-f)/f, + .2 dice; last layer's bias starts at a 5% chance of inside | same reason given; squared error .090 against .262 |
| ZeroShape 2312.14198 (2024), code | plain inside/outside cross-entropy, a near-skin weight that is set to 1 | does not name it |
| SuperFlex, superflex/ | .2 of minus log overlap of the union, inside = sigmoid(-distance/.001) | overlap makes them solid |
| V-Net 1606.04797 (2016), where dice comes from | dice 2 sum(pg) / (sum p^2 + sum g^2) | "trapped in local minima", "strongly biased towards background" |
| InstantMesh 2404.07191 (2024), code | a shape all of one sign gets its middle set inside and its edge outside, by hand | mesh cannot be drawn when empty |

Outline through a distance: IDR 2003.09852 (2020), S = sigmoid(-a min over the look of f), cross-entropy with the mask over the looks that miss or lie outside the mask, divided by a and the number of looks, a from 50 doubled 5 times. The nearest place on the look is pulled even when nothing is hit. ObjectSDF++ 2308.07868 (2023): each shape's opacity drawn with the whole scene's see-through, absolute error to its mask, so what is hidden behind another is not pulled empty.
Not found: a paper on the absolute error of distance through a frozen reader preferring empty.

## Shapes as corners and faces, or curved patches (28 Dec 2026)

Question: who goes from a picture to a surface said by its own corners, edges, faces or curved patches, in one pass, with no denoiser and no points or depth in.

Nobody we found does all of it. The leaders that join corners or patches all denoise or write piece by piece. The one-pass ones say loose convex pieces (I2CD) or one loose triangle per pixel (TriSplat).

| Paper | In, out | One pass | Curves | Hollow | Solid | Unseen shapes | Code, weights |
|---|---|---|---|---|---|---|---|
| I2CD 2610.03453 (i2cd/) | picture; up to 12 convex pieces of 12 planes | yes, on a frozen Hunyuan3D-2-mini, .51 s | flat faces only | only by several pieces | yes | IoU 65.7 on OmniObject3D and GSO | promised |
| TriSplat 2605.26115 (trisplat/) | several pictures; a triangle per pixel | yes, .57 s | by many triangles | seen side only | no, loose | ScanNet normals off 27.9 degrees | both out, MIT |
| DreamCAD 2603.05607 (dreamcad/) | picture; joined Bezier patches, one per voxel face | no, flow, 15 s | yes | openings yes, small holes can be lost | a joined skin, can be made a CAD solid | Chamfer x1000 20.16 on Objaverse | none found |
| BVHMesh 2612.33031 (bvhmesh/) | picture; about 6,000 triangles | no, flow, 14.8 s | by many triangles | yes | no, open edges | Toys4K Chamfer 53.54, level with TRELLIS.2 | both out, MIT |
| UniBRep 2610.04092 (unibrep/) | picture; CAD solid | no, flow, then fitting, 3.88 min | yes | yes | yes, when valid | 72.5% valid on 40 furniture | promised |
| PixARMesh 2603.05888 (pixarmesh/) | picture, masks and depth; a room's meshes | no, token by token | by many triangles | yes | not checked | scene F 33.55 | see its row |

Why joining is hard in one pass: DreamCAD says patches said straight from the numbers come out apart or overlapping, and losses alone do not join them; it starts from a voxel skin whose neighbours share border points (Sec. 4.1). TriSplat names the same limit for itself: a loose heap, with as many triangles as pixels (conclusion).

By abstract only, all denoising or token by token: Meshy T2 2607.28675 (repo has no code yet), TaoFlowForge 2609.37139, MeshCarve 2610.09723, Rattan 2611.36991, MeshOctave 2609.38985 (corners and edges); HoLa 2504.14257, Img2CADSeq 2605.13293, ConCAD 2609.34494, CAD-Coder 2505.14646 (CAD). One pass but not from a picture: SurfDist 2507.08223 (closed smooth patches, from 3D volumes), 2603.09285 (convex pieces, from a 3D shape), 2606.02406 (roof edges as a DETR set, from points, segmentation and depth). MeRM 2611.35307 is one pass, but from 4 to 8 pictures with known cameras to a dense field, not corners.

## From pictures straight to the shapes of a whole scene, no depth in between (28 Dec 2026)

Asked by the user: is our idea already done? Nobody found does all of it. But the narrow part, a picture straight to the shapes of a whole still scene, is done: DistScene (separate whole things and the room, by a denoiser) and FLM-Occ (simple solids, one pass). A video straight to one still room surface was done in 2020 (Atlas). What we did not find: a video to separate whole shapes, floor and walls included, with motion, in one pass and with no depth.

The closest (method read in the TeX):

| work | no depth in between | separate shapes | unseen back | floor and walls | moving things | one pass | trained on | how good | code or weights |
|---|---|---|---|---|---|---|---|---|---|
| DistScene 2610.06960, distscene/ | yes | yes, each whole, no masks | yes | yes, one piece; ceiling often missing | no, one picture | no, a denoiser, then each thing refined | 125k made-up scenes | 3D-FRONT scene F 71.6, MIDI 53.5; box IoU 0.369 | project page only |
| FLM-Occ 2606.21373, flm_occ/ | yes (Depth Anything notes, not its depth) | simple solids, not whole things | yes, coarse | yes | no, one picture | yes | true occupied voxels of rooms | Occ-ScanNet IoU 65.3 with 32 solids | not checked |
| C4RT 2612.29812, c4rt/ | says depths of every surface on a ray, from one shared set | no, one thing | yes | only in its still room version | yes, hidden points too | no, 50 steps | 690K still, 49K moving assets | Objaverse-Anim Chamfer 2.25 | none found |
| ProxyVerse-15K 2611.36315, proxyverse/ | no, Pi3X notes and depth, cameras given | boxes of 27 classes | by template | ground, walls as a map from above | yes, 8 frames | yes, then rules put it together | 112 h of real video, automatic labels | walking vehicle F1 0.404, building IoU 0.154 | to be released |
| OVOW 2606.31388, ovow/ | no, VGGT depth | yes, whole meshes of named things | yes | ground only, a fitted plane | yes, stiff and bending | no, a chain of ready models | nothing | own bench, 3 to 5 things, scene IoU 0.440 | code out |

A single surface for the whole scene, no separate shapes, still:

| work | what it is | verdict |
|---|---|---|
| Atlas 2003.10432 (2020), NeuralRecon 2104.00681 (2021), atlas/ | video with cameras to a signed distance room, no depth map; ScanNet F 0.636 and 0.619 | the first to do it |
| SimpleRecon 2208.14743, FineRecon 2304.01480, atlas/ | good depth plus plain fusion, F 0.671; or depth fed into the grid | why depth won: finer and cheaper on the seen surface |
| IVGT 2605.16258, ivgt/ | pictures without cameras to a signed distance askable anywhere, on VGGT's notes; ScanNet F 0.647 | the 2026 Atlas; depth only on the side |
| Fus3D 2603.25827, fus3d/ | the same from learned 3D questions; single things | reads the notes before the depth head, and beats that head plus fusion |
| Seeing Behind the Frames 2612.39658, behind_frames/ | is any spot surface, spots no frame saw included; unseen F1 0.56, VGGT-style 0.17 to 0.23; cameras given, depth guessed inside | trained with questions on unseen spots |
| ViGT 2602.05573 (agent read) | driving pictures to occupancy at any spot, taught by LiDAR; Occ3D IoU 0.566; code out | no shapes, one moment |
| LatentSurflo 2612.29386 (abstract) | pictures without cameras to a whole room, unseen parts included, by two denoisers and a mesher | the strongest claim on unseen rooms; read next |
| IPDRecon 2509.25744 (agent, table only) | Atlas line, cameras given, ScanNet F 0.722 | depth inside not checked |
| Surf3R 2508.04508; PanoRecon, CVPR 2024 (snippet) | through Gaussians; through depth, split into things and walls | no |
| VSurf 2612.10398, Grog3D 2612.16782, GPOcc 2602.21552, GPOcc++ 2607.13481, OccAny 2603.23502 (agent) | VGGT-type depth or points first, then surface or occupancy | depth in between |

Others seen, not already in this file:

| work | what it is | why not all of ours |
|---|---|---|
| CADRoom3D 2612.06233 (agent) | one picture to CAD models and wall planes in 63 ms | shapes picked from a library, through points and masks |
| InstanceRecon 2611.37891 (agent) | things and the room as volumes | DA3 depth, SAM 3 masks, still |
| WorldSculpt 2609.05416 (agent) | up to 701 separate meshes | cameras, masks and boxes given; one by one; still |
| Building Rome 2610.08790 (agent) | one mesh up to 280 m, unseen filled | through MoGe-3 points; one piece; still |
| AGT 2612.12136 (agent) | driving video to moving Gaussians, code out | through depth; fills only behind what is stuck to the car |
| Unified 4D Reconstructor 2612.01487 (agent) | per-pixel depth over time | seen side only |
| PhysVerse 2612.04049 (agent) | depth, Gaussians and material in one pass | through depth |
| UniGaussianGPT 2612.07585 (agent), Splatialize 2612.01512, TracksTo4DGS 2612.00210, DreamTraj 2608.00486, ReGIC 2612.07983, GENA3D 2511.21945 (snippets) | mostly Gaussians or generators | not read |

What the closest ones show, by their own tests: a network's notes hold more than its depth head gives (Fus3D); making the room together with the things makes the things better (DistScene, F 30.0 to 41.0); answering in one go blurs the unseen back while a denoiser does not (C4RT); a point needs to know which surface it is on, or its motion is averaged with what it touches (C4RT).

## Borrowing the taught lifting part of a picture-to-shape model (29 Dec 2026)

Question: is there a ready network part, after the picture encoder, that turns picture notes into a whole shape and is worth borrowing? One pass, signed distance or occupancy, for one shape in clutter, tunable with our notes, free for research, small enough.

Yes, one: TripoSR's. Nothing newer fits better. No paper tests any of these with another network's notes on single shapes in a cluttered scene.

| part | takes in | gives | one picture, unseen things | code, weights, licence | verdict |
|---|---|---|---|---|---|
| TripoSR 2403.02151 (triposr/), 16-layer transformer | a list of 768-number notes, cross-attention | three planes, read at any point | as released F@0.01 .257; tuned by SDFer to signed distance .550 (sdfer/) | all out, MIT; about 6 GB | best |
| Fus3D 2603.25827 (fus3d/), 3D questions | middle notes of VGGT, a cousin of Pi4 | signed distance grid 64^3 | .259, taught on 2 to 8 views | all out, MIT but its VGGT part; 7 to 17 GB | runner-up |
| Real3D 2406.08479 (in triposr/) | as TripoSR | as TripoSR | pictures only, no shape score | weights tagged MIT | another start for the same part |
| ZeroShape-W 2403.14539 (zeroshape_w/) | depth and masks, not notes | occupancy | real covered things F 34.2, ZeroShape 30.2 | none found | the best in clutter, nothing to take |
| LaRI 2504.18424 (lari/) | picture | ray crossings, a kind of depth layers | near TRELLIS on GSO | out, no licence file | not a signed distance |
| Mix3R 2605.03359 (abstract) | notes of a reconstruction network, tied into TRELLIS | voxels, then a surface | not read | not checked | a denoiser; shows such notes can feed a taught generator |

SDFer's own test of the borrowed part (8K things): all of TripoSR frozen .264, tuned .563. So it must be tuned, not only plugged in.

Where only a denoiser is strong: a sharp, sure-looking hidden back when the picture says little (TRELLIS.2, TripoSG, SAM 3D). One-pass parts give the average back there.

## Newer than TripoSR (29 Dec 2026)

Question, from the user: is there a newer and better TripoSR? Yes in score, but no released one-pass part with a free licence. Scores compare only inside one paper's table.

One pass, no denoiser:

| model | against TripoSR | shape written as | code, weights, licence |
|---|---|---|---|
| SDFer 2612.07916 (Dec 2026) | F@0.01 .550 against .257 | three planes, signed distance | none found; it is TripoSR tuned |
| ReLi3D 2603.19753 (Mar 2026) | not in its table. CD .105, SF3D .132, SPAR3D .152, Hunyuan3D .133; but FS@0.1 .322, SF3D .543 (tab:comparison_3d) | three planes, 3 x 40 x 384 x 384 | code, weights open to download, Stability community; asks for camera poses |
| SPAR3D 2501.04689 (2025) | CD .120 against .145 | three planes, after a small point denoiser | weights gated, Stability community |
| SF3D 2408.00653 (2024) | CD .098 against .111 | three planes, 3 x 40 x 384 x 384 | weights gated, Stability community |

TripoSR itself: 3 x 32 x 32 notes of 1,024 numbers, enlarged to three planes of 40 channels (its config.yaml); MIT.

Denoisers:

| model | score | shape written as | code, weights, licence |
|---|---|---|---|
| TRELLIS.2 | JoVox's table, Toys4K: CD .524 against TripoSR .781, voxel IoU .402 against .320 | small cubes, about 2,200 x 32 numbers at 512 | all out with training code, MIT |
| Hunyuan3D 2.1 | UniLat3D's table, Toys4K: ULIP 42.67 against TripoSR 35.30 | a list | all out with training code, Tencent licence |
| TripoSG | JoVox's table: CD .525, IoU .372 | a list, 512 to 4,096 notes | weights MIT, no training code |
| SAM 3D | no TripoSR row. Real clutter: F1@0.01 .234, TripoSG .153, TRELLIS .148, Hunyuan3D 2.1 .140 | small cubes | weights gated, SAM licence, no training code |
| FILIGREE3D 2609.34900 (Sep 2026) | no TripoSR row. Toys4K F1@0.01 .974, Hunyuan3D 2.1 .668, TRELLIS.2 .632, own claim | small cubes, up to 2048^3 | no link in the paper |
| Direct3D-V3 2611.26511 (Nov 2026) | no TripoSR row. Uni3D .4198, Hunyuan3D 2.1 .4187, TRELLIS.2 .4172 | small cubes of raw signed distance | weights MIT, training code not yet; needs a rough mesh first |
| FLiTo 2612.29504 (Dec 2026) | no TripoSR row. One step, about 0.2 s; Uni3D .381, SAM 3D one step .360, SAM 3D full .392 | a list, read into Gaussians and a mesh | all out with training recipes, weights for research only |

### What borrowing TripoSR's picture-to-shape part would take (29 Dec 2026)

Read: TripoSR's paper, config and code (tsr/system.py, utils.py, run.py), SDFer's TeX. Nothing was run. Lines marked (worked out) are ours, not theirs.

What goes in:

- One RGB picture, 512 x 512. Its own picture network, DINO ViT-B/16 (the first DINO), gives 1,025 notes of 768 numbers (count worked out). The lifting part takes any list of 768-number notes, but it was only taught on these; Pi4's would need a translating layer, and we have read nobody who tried.
- One thing, cut out by a mask, on flat grey (.5), centred by its box, its longer side filling .85 of the picture (the default of run.py).
- No camera is given: it guesses the lens and the view.
- The shape sits in a cube from -.87 to .87. SDFer sets the longest side to 1 and the centroid at the middle, so size and place in the world are not said.
- Turn: the planes are turned with the input camera (SDFer turns its questions and its true facings by the camera's rotation, and TripoSR's own mesh by the same one). So the true shape is needed in the camera's frame, and which way is up need not be given.

What SDFer changed (sec. Method, Training Recipe):

| part | setting |
|---|---|
| picture network | frozen, notes worked out once and kept |
| 16-layer lifting part | LoRA of rank 16 on every linear layer; about 7.7M taught numbers (worked out) |
| enlarger to 64 x 64 x 40 planes | taught in full |
| reader | density reader thrown away; new one, 6 layers of 128, 103K numbers, reads the planes and the spot's own place (waves), gives one signed distance |
| loss | (said - true cut to +-.1)^2 + .001 slope-one + .001 facing (spots within .05). Slopes by finite difference, step .01 down to .002, since PyTorch cannot differentiate the plane reading twice |
| spots | 32,768 a view, 75% anywhere, 25% near the surface |
| rates | AdamW; reader up to 1e-3 (OneCycle), lifting part 1.5e-4 constant |
| data | 100,000 Objaverse things, 10 grey views each at 256 px, 640,000 taught views |
| cards | 4 RTX A6000 (48 GB), 8 views a card, 32 a step |
| steps | small study: 8,000 things, 64,000 views, 50 rounds, so about 100,000 steps (worked out). The main run's steps are not given |

Not given: hours, and memory used. Only bound: 8 views with all their spots fit in 48 GB. TripoSR's README says about 6 GB just to run one picture, so tuning on the 8 GB laptop is doubtful; NSCC is the place. No SDFer code or weights found, so the loss, reader and LoRA would be written by us; TripoSR's code and weights (1.68 GB) are MIT.

What in our scenes breaks it:

| ours | theirs | what happens |
|---|---|---|
| covered shapes: of the 309 new big and middle ones, only 94 have under .15 of the facing side covered or cut, 107 have .15 to .5, 108 have .5 or more | whole things only | the cut-out has a bite in it, which it may take for the shape; and centre and size come from the seen part, not the whole |
| several shapes in the crop | one thing, one answer | nothing says which one is meant except the mask. So a mask has to come first, which is the pipeline our rules exclude; true masks make it a diagnosis only |
| a shape at the side of a wide view | thing in the middle of the picture | seen at a slant; the camera has to be turned to look at the crop's middle, for picture and truth alike |
| thin rods and plates, sides .02 to .1 of the longest | a plane cell is .027 of the longest side | thinner than one cell; SDFer names thin parts as its weak spot |
| textured, lit, shadowed, in 384 px pictures | SDFer: untextured grey renders at 256 px, no real photos tried. TripoSR: textured renders | SDFer's score says nothing on texture; small shapes are only blown-up pixels |
| floor and huge walls | not things | out of reach |

Which way is up does not break it by itself; a strongly tilted camera is untested in SDFer (scored at one view, 30 degrees above).

We already tried TripoSR as released: results.tsv 2026-11-19, triposr_shape_prior, 400 Kubric things, laid on the truth by the best turn, size and shift. Far side off by .41 cells against .54 for imagining nothing; .44 against .51 with under half the facing side seen. A little help on big, well-seen ones. The front was not reported in that row. Running it untuned again would not settle this question: SDFer with the lifting part frozen gets .264, tuned .563.

Smallest test that would tell us, one arm:

1. Cut each taught shape of the 810 pictures by its true mask, on grey, .85 fill, 512. Truth in the camera's frame turned to the crop's middle, centred and sized by the seen hits, as seen_box_notes does, so covering does not hand over the true box in the input.
2. First lay about 20 of the released model's shapes over the truth by eye. This only checks turn, framing and size; a wrong turn would look like a failed idea.
3. Tune as in SDFer's table, saves at 3,659 and 7,849 steps, same shapes left out as pieces_notes. Time the first 50 steps before asking for the card; no paper gives the time.
4. Score on the same 309 (308) new big and middle shapes against pieces_notes: front .508, outline / eye 15 .696 / .281, far half overlap .336. Both had truth about which pixels are the shape (true mask, true mates), so the comparison is fair on that.
5. Set beforehand: worth it if front is up .06 or more, or eye 15 up .03 or more, past the paired spread. Report the 94 / 107 / 108 covered groups apart.

How to read it: no gain even on the 94 nearly whole ones, drop it. Gain there but not on the covered ones: the taught form carries over, the cut-out does not. Gain on all: worth asking how it could be had without a mask. Limits: a loss is not proof against it, since SDFer's smallest study had 8,000 things and about 100,000 steps; a gain does not say whether the taught lifting part, the finer crop or the planes gave it, and the same network from scratch would be the next run, only after a gain.

## Why a network with one list per shape falls to the average on new shapes (29 Dec 2026)

Question: ours learns its taught shapes (.70 to .89) but stays at the average on new ones (.29), even on the seen side with the true points given (.32). Is it known, and what makes the seen side followed?

Known. HPN (hpn/) is nearly our test: true seen depth in, one code for the shape, new kinds. Its seen side gets F 28.6; the same kind of network reading 64-pixel patches gets 67.3. The hidden side barely moves, 22.7 to 27.3.

| work | what it shows | what goes in | fits ours |
|---|---|---|---|
| HPN 2104.00476 (hpn/) | reading patches fixes the seen side; 1% of the data is enough for it, one code with all the data stays below | true depth | the lesson only |
| Tatarchenko 1905.03678 (tatarchenko/) | networks score as look-up does, .38 to .47 against .46 and .57 | picture | a test, not a network |
| Yang 2208.02676 (local_features/) | local picture notes: new kinds F 50.1, one pooled list 35.5 | picture, points in between | the local reading |
| GIN (local_features/) | without local 3D features new kinds .40 to .28 | picture, through depth | the lesson only |
| DISN 1905.10711 (local_features/) | a spot reads the notes where it falls in the picture; hardly helps on taught kinds | picture | yes, as a way of reading |
| ConvONet 2003.04618 (conv_onet/) | codes on planes or a grid, .88 against .76 | points | codes with a place, yes |
| LIG 2003.08981, CoFie 2406.03417, LDIF 1912.06126 (local_features/) | small local codes carry to new kinds when fitted to the surface; not when guessed from one summary | a given surface | the warning |
| SDFer 2612.07916 (sdfer/) | three planes asked of all the picture notes, signed distance, 8K shapes F .563 on new ones | picture | yes; smooths thin parts, starts from TripoSR's teaching |
| NOVA3R 2603.04179 (nova3r/) | codes not tied to pixels; seen side below MoGe | picture | no, a denoiser and points |

No paper read shows the seen side followed exactly on new shapes in one pass, without depth and without a denoiser, nor how the score grows with the number of taught shapes there.

## A network that builds a scene the way a modeller does (29 Dec 2026)

The question: a network that puts down simple shapes for the whole street first, then pulls, presses and splits them, lays the picture on and looks from another side, and keeps going. Found: nobody has the whole loop learnt for a scene. Each piece exists alone.

### 1. Simple shapes first, then refined, learnt

| who | what works | score | code | what broke |
| --- | --- | --- | --- | --- |
| facade_procedural/ 2611.03143 | facade photo to split and repeat rules, looks at its drawing, writes again | windows right .61, .77, .80 over 2 rounds | none found | front only, building's bulk is a default box |
| FLM-Occ 2606.21373 | room picture to 32 shapes, moved by small steps in 4 layers | IoU 65.3 | see its row | never looks at its own render, fixed count |
| prim_agent/ 2003.12397 | 27 boxes, drag and delete, then edge loops | IoU .31 plane, .51 guitar | not checked | one class per network, low overlap |
| edit_programs/ 2406.02383 | draft, then one local edit at a time | 3D IoU 83.3 to 85.3 | yes | single shapes, voxels in |
| MAVE, SceneAnything, seig/ | whole scenes, by an untrained agent | SEIG PSNR 13.58 | MAVE only | slow, not learnt; a part missed in the blockout never comes back |

### 2. Add one more, split, or stop

| way | who | what broke |
| --- | --- | --- |
| end token | PrimitiveAnything, SceneScript, ArcPro 2503.02745 | said one after another; no going back |
| an "exists" score per question | SuperStream, PrITTI, Entity3R | the most is fixed |
| fixed count | I2CD (empty ones dropped, 11.94 of 12 stay), FLM-Occ | no choice made |
| reward or schedule for fewer | prim_agent/ (6.62 boxes to 2.06, IoU .373 to .333), Fine-to-Coarse (128 to 7) | some overlap lost |
| say which one to split | boxsplitgen/ 2602.20666 | the user sets how many; no picture in |
| say one edit: add, remove, change | edit_programs/ | stop comes from a search over the score |
| add where it lowers the picture error most | l2d2_gs/ 2606.29374 (24.19 dB against 23.78 for the same count at the start) | fixed budget, needs LiDAR |
| stop when plan and photo agree, or rounds run out | facade_procedural/ (2), seig/ (5) | judged by a language model |

### 3. How the loop is taught

| way | what it gives |
| --- | --- |
| recorded steps alone | weak: codingdino/ .450 to .449; blenderforge/ 1.5 to 24.0 |
| the right fix worked out on its own wrong drafts | best with true shapes: edit_programs/, CADReasoner 77.3 to 83.1, prim_agent/ (.082 to .131 plane) |
| reward alone from nothing | fails: prim_agent/ .082 |
| reward after one of the above | best end: codingdino/ .887, blenderforge/ 36.0, prim_agent/ .179 |

Two to three rounds give nearly all; small changes beat saying it all again (see "How a learnt look and fix is taught").

### 4. The picture laid on the shapes, seen from another frame

No one-pass network for simple shapes that is taught or checked this way was found. The nearest:

| who | what | what broke |
| --- | --- | --- |
| Façade (Debevec 1996) | blocks fitted to photos, picture projected on them, seen from another photo | by hand and per scene |
| FTSplat 2603.05932 | triangles in one pass, taught through a renderer | needed points from DA3 or VGGT as teacher, weak where hidden |
| Reliev3R 2604.00548 | taught with matches between frames, no 3D truth | output is depth; plain pixel error fails for points behind the camera, plain distance shrinks all to the camera, so it uses the angle between rays |
| codingdino/ 2611.40817 | reward from likeness of the render | looks get better, chamfer does not (.021 to .024) |

### How modellers say they do it

From written guides. The Ian Hubert video was not watched (no transcript found).

| # | move | check after it | stop | user said it? |
| --- | --- | --- | --- | --- |
| 1 | match the camera to the photo first (fSpy: lines that are truly parallel, one known length), then lock it | a drawn box sits along the photo's lines | the lines agree | no |
| 2 | set the real size from something known (a door, a 180 cm person) | the figure looks right beside it | | no |
| 3 | big flat shapes and boxes for the whole street | outline and proportions only, through the locked camera | big shapes read right | yes, but not that proportions are the check |
| 4 | cut lines across a face, push windows in, pull ledges out | edges line up with the photo; if they all miss, mend the camera, not the shape | | pull and press yes; mending the camera no |
| 5 | big, then medium, then small; never big to small | step back and look at the whole | "afraid to break the blockout" means too much detail too early | partly |
| 6 | make one window or section well and repeat it | preview the whole facade | | no |
| 7 | a new shape only for what is built separately in real life; else cut or pull the one there | | | no |
| 8 | project the photo on through the locked camera | look with a second camera from the side; stretched picture shows a wrong shape | | yes |
| 9 | tiny things stay in the picture, not the shape | | right from the distances and sides that will be seen | no |

Usual mistakes: skipping to detail too fast, proportions not measured in the blockout, vanishing lines that are not parallel, lens bend, picture not lining up across two faces. No guide gives a stop rule for all cases. Rough and finished pieces live side by side, and undoing is normal.

Sources: 80.lv (cozy wooden house, modular buildings, ruined tower), Tuts+ photo modelling in 3ds Max, Blender Artists 1394133, 1652654, 431924, Polycount 79673, 122740, dbbd.sg p=3279 read; CG Cookie, World of Level Design, 80.lv Ankara and Favela as search snippets only.

### The recipe to copy, and what nobody has

1. One pass says the big flat shapes and boxes, each with an "exists" score (FLM-Occ's small steps, SuperFlex's or I2CD's inside/outside loss on all shapes together).
2. Draw them; look at the notes where each shape lands, and the difference (SPARC, PyMAF, ReSplat).
3. One small change per shape: move, press or pull a face, split, add, drop (edit_programs/).
4. Teach on its own drafts, the right change worked out from the true shapes; splits from true shapes merged backwards (boxsplitgen/); some drafts from truth plus noise; gradient cut, 2 to 3 rounds; a small price per shape.
5. Last, a reward from the picture laid on and seen from another frame, always with a shape cue beside it.

This joins parts of different papers; nobody has run them together. Unsolved: a learnt add, split and stop for a whole scene from video, and step 5 as a teacher of solid shapes.

## How a player that acts in a 3D world is built and taught (29 Dec 2026)

Question: the player that flies around its own build, edits it and says when it is done. How are the best agents of this kind built and taught? Found: nobody flies and edits from one list for a whole scene from a video with a small network. The nearest are tree_diffusion/ (edits, 2D) and tvrbench/ (flying).

### 1. What it sees in one turn, and memory

| who | sees | memory | what it showed |
| --- | --- | --- | --- |
| tree_diffusion/ | target, its render now, its list now | none | without its render "drastically" worse |
| sov_cad/ | target from 3 sides, its render from 3 sides | all steps | without its render .23 to .31 Chamfer |
| tvrbench/ | view now, target | last 3 views and moves | 77.0 against 64.8 with moves only; untrained, everything 3.2 against 7.2 for nothing |
| hestia/, GenNBV 2402.16174 | view, camera, a map of cells and which faces were seen | the map | GenNBV map alone 84.6% seen, camera alone 76.6, all 98.3 |
| alphastar_unplugged/ | the game as lists | none | none 84, LSTM 70, Transformer 85 to 89 |
| stale_history/ | frames and own old moves | full | old moves get copied: -51.5 to -93.4 points |

So: the build itself is the memory, plus a map of what was seen from where, and at most the last 3 looks. Not the list of old moves.

### 2. The list of moves

| who | how it is said | per turn |
| --- | --- | --- |
| alphastar_unplugged/ | which move, which units (pointed at), which place, one after another | one |
| tree_diffusion/ | where in the list, then what goes there, forbidden ones masked | one |
| sov_cad/ | kind (12) and up to 20 amounts in 256 steps | one |
| tvrbench/, viewsuite/ | fixed steps (.25 m, 45 degrees), saying it again is the amount | one; several |
| hestia/ | where to look, then where to stand, plain numbers | one |
| blenderforge/, ComActor 2606.13239 | writes code; blenderforge has look and edit in one list | many |

Nobody measured one against many. Only the language models have looking and editing in one list.

### 3. When to stop

- Stop as one move of the list, taught by examples that end: tvrbench/ wrong stops from over 75% to 0 to 2%.
- A set count: Hestia, GenNBV, VIN-NBV all just run out.
- A grader's bar: critichack/ "over .6" fires on 89% of wrong runs.
- A price on turns: COSMO-Agent 2604.05547 takes .02 per turn after the first good answer, at most .10. No test of it alone.
- No reward for the way there: COSMO stopped using its tools and guessed, 74.5 to 36.0.
- ComActor sometimes stops when the code runs, wrong shape or not.

### 4. The grader

| use | who | result |
| --- | --- | --- |
| guesses how far from done, taught from the true count, picks which try to go on with | tree_diffusion/ | fewer tries needed |
| guesses the gain of each next view, taught from truth, in 15 steps | vin_nbv/ | .20 against .33 by play |
| value only, thrown away after | Hestia, GenNBV, alphastar_unplugged/ | normal |
| the reward itself | critichack/ | right +10.2, wrong +10.9 |
| the reward, checking only that enough is there | Optimistic Verifiers 2611.21538 | grader says 1.0, truth .731 to .667 or .639; it pads. A price for what should not be there is what they advise |

A grader that points at the wrong spot and is fed to the player as an input was not found tested with and without. From truth we can check it ourselves.

### 5. How taught, how much, on what

| who | how | how much | machine |
| --- | --- | --- | --- |
| tree_diffusion/ | spoil a true list 1 to 5 times, teach the shortest way back; 1 in 5 from a random list; no play | endless | 3 days, one A6000 |
| sov_cad/ | recorded builds, no play | 39,430 builds | one A6000, hours not said |
| vin_nbv/ | true gain, no play | not said | 1 day, 4 A6000 |
| hestia/ | play | 5 million steps, 256 worlds | 1 day, one A6000 |
| GenNBV | play | 32 million steps, 256 worlds | 1 day, one V100 |
| tvrbench/ | shown 46.8 or 53.0, then play 64.8 or 77.0 | 1,600 paths, then up to 6,400 plays | not said |
| viewsuite/ | play alone 3.2; own play turned into shortest paths 47.8 | 3 rounds | 8 GPUs |
| ComActor | shown 58 to 88, then play 90 | 42,000, then 2,156 | 8 A100, hours not said |
| blenderforge/ | shown, then play | 64, then up to 3,840 GPU-hours | 8 to 16 RTX 5090 |
| prim_agent/ | the right fix on its own mistakes, then play | see its folder | see its folder |

So: showing gives most of it and is cheap. Play from nothing fails when the reward is rare (viewsuite/, prim_agent/), and works in a day only for small networks with a reward every step.

### One turn of our loop, put together from these

Joined by us; nobody has run it together.

| step | what happens | fixed or learnt | from |
| --- | --- | --- | --- |
| 1 draw | the engine draws the build from where the player stands: how far, which way it faces, which shape | fixed | tree_diffusion/, sov_cad/ |
| 2 lay beside | on a real frame's camera, that frame's notes; elsewhere none, marked as none | fixed | |
| 3 grade | marks on the drawing where it is wrong, and how far from done in steps | learnt, from truth | tree_diffusion/, vin_nbv/ |
| 4 say one move | which move (fly, edit, add, drop, done), then which shape (pointed at), then how far in steps; forbidden ones masked | learnt | alphastar_unplugged/, sov_cad/ |
| 5 do it | the engine moves the camera or the shape, and marks which sides were now seen | fixed | hestia/ |
| 6 again | the player gets only the build, the seen map and the last 3 looks; ends on done or at a set count | done learnt, count fixed | tvrbench/, stale_history/ |

Lessons: a true scene, spoilt 1 to 5 times, with 1 in 5 from our own block-out; the answer is the first step of the shortest way back. If the mistake cannot be seen from here, the answer is to fly to where it shows best. If nothing is left to mend, the answer is done. Then the same on the player's own builds. The flying and done lessons are ours, not from a paper.

If play is added later: the reward is the true drop in 3D distance each turn, less a price per shape and per turn, never the learnt grader.

Leave out of a first version: play, the picture in its mind, free flying (choose among the video's frames and a set ring of side views, as VIN-NBV chooses among 120), nudging the camera, push and pull, a long memory, many moves in one turn, the grader as a reward.

Main unknown: a whole street with 64 shapes at one edit per turn may need hundreds of turns; the papers here work with 5 to 40.

## How a learnt look and fix is taught (29 Dec 2026)

Question: a small network writes one shape's numbers from frozen notes, sees where the shape lands, and writes a change, about three rounds. How is such a loop normally taught?

| work | starts in training | gradient between rounds | weight of rounds | network | what is fed | rounds and score |
|---|---|---|---|---|---|---|
| SPARC 2210.01044 (sparc/), nearest to ours | far random, then its own next two | cut, weights step after each | same | one | the shape's projected points, their depth and facing, beside the picture's | 1, 3, 5: 26.4, 31.8, 31.3 |
| DeepIM (deepim/) | truth with noise, then its own | cut | same | one | render and picture | taught 2: 76.3, 86.2; taught 1: 57.4, 58.8, then 54.6 |
| MegaPose (megapose/) | truth with noise, then its own; code adds a round every 100 epochs up to 3 | cut | summed, same | one | render and picture | not given by round |
| FoundationPose (foundationpose/) | truth with noise | one round only | - | one | render and picture with depth | 5 at test |
| RAFT (raft/) | zero, then its own | cut | .8^(N-i) | one; separate ones worse | notes looked up where the guess lands, the guess itself | 1, 3, 8, 32: 4.04, 2.14, 1.61, 1.43 error |
| PyMAF 2103.16507 (pymaf/) | its own | cut (code) | each graded | three; a single one also works | picture notes read where the shape lands | 80.3, 76.6, 75.1 mm |
| ReSplat (resplat/) | its own, first network frozen | cut (code) | .9 | one; separate ones worse | difference of notes and pixels | 28.17, 28.73, 28.96, 29.07 dB |
| InfiniSplat v2 (infinisplat_v2/) | its own | cut, but memory passes | .9 | one | gradient of the picture error | 16.96 to 17.61 in three |
| LoopT3 (loopt3/) | its own | passes, but not through the fed error | .8 | one, told the round | picture error | first +.20 to .36 dB, second at most .05 |
| CADReasoner (cadreasoner/) | its own, made on shapes it was not taught on | cut | same | one | render, target, last program | 1 to 5: 77.3 to 83.1 |
| IEF 1507.06550 (ief/) | fixed start, a set path to the truth | cut | one round added at a time | one | the guess drawn on the picture | 81.0, one-shot 74.8 |

Loops that did not beat one shot:
- PyMAF: re-reading the same whole-picture notes 84.3 mm against 84.1; reading where the shape lands 79.6.
- LoopMap 2612.10865: looping only the heads 59.4 against 59.5.
- DeepIM taught for one round: worse at round 4 than at round 1.
- IEF: saying the whole answer again each round 73.4, one shot 74.8; small bounded changes 81.0. All rounds taught at once lost almost 10.
- MoGe-3: a refiner on the flat picture 46.6 to 47.0.

Same-size tests: ReSplat, one step four times deeper 28.40, four shared rounds 29.07. LoopMap, four loops 67.6 against at most 62.1. Against the shared network: Cascade R-CNN, same head again 34.9 to 35.4, separate heads 38.9; WAPR uses a wide-start network, then a small-correction one.

Not found: a loop that writes a simple shape's own numbers from one photo with only frozen notes, no depth. SPARC without its predicted depth falls from 31.8 to 18.8.

## Placing helps: what the software gives a person, and what models got from them (29 Dec 2026)

Question: a modeller is not asked for the exact place, the software helps. Which helps, and did they help a model? 13 papers, TeX read in part (method, ablations, limits).

Software: Unreal has steps for move, turn and scale, End drops to the floor, V snaps corners, surface snap can also turn to the surface (Epic's actor snapping page, read). Blender (steps, corner, face, turn to the face), Unity (V corner, Ctrl+Shift surface), SolidWorks, Onshape and Fusion (mates: touching, parallel, concentric, distance, lock) from search extracts only. Blockout guides keep naming two, steps and surface snap; nobody measured use.

| work | who finds the place | with against without | when it goes wrong |
| --- | --- | --- | --- |
| scenerig/ 2610.28585 | model picks the thing and the kind of move, a search near by finds the amount, after standing it on what is below | robot replay 20/25 against 11/25 when the model says the amounts; mask overlap .819 against .792; layout the same (F1 .93, .92) | settling raw places all at once hurts: overlap .705 to .664 |
| layoutvlm/ 2412.02193 | model says rough numbers and relations, solver joins them | score 58.8; numbers only 6.7; relations only 41.0. Taught small model 39.5 against 6.8 on numbers | relations that disagree with its own rough numbers are dropped; without that 46.4 |
| scene_programs/ 2510.16147 | program with relations, local search fixes | errors 12.3 to 1.1 a scene; preferred 74.3% over unfixed | gradient on each thing alone leaves fewer errors (.5) but loses the arrangement, preferred only 38.6% over ours |
| physcensis/ 2602.14968 | model says on, left of, solver places | moves .003 on settling against .154 for numbers; VQA .704 against .592 | not tested |
| robosnap/ 2607.06699 | fit with a support graph, then settle | collisions 2.6%; settle only 35.6%; no graph 42.8% | |
| rest3d/ 2605.30338 | fit following the support tree | stable 94.9%, 0 failed; all at once 89.4%, 10% failed | walls not modelled: pillows leaning on one end up on the ground. A missed shelf shifts the layout |
| simuscene/ 2606.03994 | settle one by one | error .555 to .128 over all steps | order matters, an early mistake is never mended |
| simnetpp/ 2612.13621 | repair by least motion | stable 41.9 to 80.5%, chamfer .82 to 1.06 cm | unchecked repair 6.11 cm |
| sceneassistant/ 2603.12238 | model says numbers and looks again | argues a fixed list of relations misses unusual layouts | |
| directlayout/ 2506.05341 | model says numbers, taught with a reward | collisions 6.31, without reward 16.77 | |

Also opened: artisan3d 2612.14445, fysiverse 2609.31715 (supported things are corrected along gravity, not snapped to the floor one by one), clutter_real2sim 2602.12633, robolayout 2603.05522.

Tolerances they grade with: SceneRig calls overlap a fault past 8 mm and only if it got over 5 mm worse, a fall past 45 degrees; REST3D unstable past .1 m or .1 rad; BlenderFORGE placed at .5. SceneRig's 5 to 10 cm layout score cannot see what its replay test sees.

Not found: a test that feeds a wrong relation or a wrong floor on purpose; snap on and off in a taught small network that builds from a photo.

## Showing the player what is off: beside, laid over, or cast onto the build (30 Dec 2026)

Question: how a refiner is shown the difference between its build and the pictures, and which way shows a small error best.

| way | work | with against without |
| --- | --- | --- |
| beside, laid over, compared directly | aha3d/ 2612.15487, table xray (language agent, one photo) | names the error: side by side 84%, + edges on the photo 86%, + depth difference 89%, + both 94%. Repairs under 1 cm: 30% to 45% when edges join the depth difference; no help when the shape is wrong too |
| difference handed over | resplat/ 2510.08575, ablation_render_error (taught network, several photos) | 27.19 dB without, 27.90 pixel difference, 28.77 feature difference, 29.07 both |
| video frame brought over by the current guess | waft/ 2506.21526, tab:ablations (taught network, flow) | points off by over 1 px: 9.44% left beside, 1.43% brought over at half size, 1.82% at an eighth. Pixels 1.37%, features 1.43% |
| same, tracking | cowtracker/ | 54.6 without bringing over, 78.0 with |
| matched by place | coop/, genflow/, gotrack/ | same start: MegaPose, answer straight 54.7, GenFlow 56.8, Co-op 58.3; other parts differ too |

WAFT and CoWTracker move by 2D flow, not by a 3D build. Not found: the photo cast onto the build and looked at from another spot, tested as a help; a split by place, turn and depth; one test of all three ways.

## How a question reads several photos of one scene (30 Dec 2026)

Quick look, no full reading. PARQ, VGGT-Det, RayDN and NCGR numbers come from a page reader, not from our own reading of the tables; Sparse4D and PETRv2 tables read by us.

| Paper | How it reads | Numbers |
|---|---|---|
| PARQ 2310.01401 (ICCV 2023), indoor boxes, posed photos | each question's 3D middle projected into every photo, sampled, averaged, then attention to all patches with ray codes; the same layers looped | ScanNet F1 at IoU .5: 30.0, without the projected sample 27.1, without the loop 27.6, without the point's position code 10.4; nearly flat after 2 rounds. Trained on 3 photos, read with 9: PARQ 31.1, PETR 21.0 |
| Sparse4D 2211.10581 | 13 spots per box (middle, 6 faces, 6 learned) in every photo, weighed, added up; again after each of 6 refinements | tab. 1: learned spots +.4 NDS, depth check +.4; tab. 2: 3 past frames with camera motion, place miss .747 to .678; tab. 4, one time step: DETR3D (one spot) .349, Sparse4D .382 mAP, other parts differ |
| PETRv2 2206.01256 | search everything with position codes | tab. 6: cameras turned up to 2 degrees at test cost about 1 mAP of 38 to 40, up to 6 degrees 3.4 to 5.1 |
| VGGT-Det 2603.00912 (CVPR 2026) | search everything, no cameras given; questions start on points of all photos | ScanNet mAP .25: 46.9, best rival on VGGT's cameras 42.5 (MVSDet, voxel or sweep, not questions) |
| NCGR 2608.03895 | grid seen from above | cameras 3 to 15 degrees off only |
| RayDN 2402.03634 | search everything | doubles along one ray are the main mistake: removing them with the truth +5.4 mAP |

Not found: projecting against searching everything with cameras slightly wrong, in one test.

## How one question is kept through a video (30 Dec 2026)

Read from TeX or code unless marked (web) page read, (abstract) or (snippet).

One for the clip, a copy per frame, or carried

| Paper | Form | What it shows |
|---|---|---|
| 4RROW 2612.01686 | 64 learnt questions, a copy in every frame, averaged over frames into one per thing | clips of about 16 s, tested to 292 frames in one pass; TAPVid-3D AJ .225, D4RT .212; SAM 3 slightly better on OVIS |
| VidEoMT 2602.17807 (CVPR 2026) | 200 carried from frame to frame, the learnt ones added back each frame | YouTube-VIS AP: not carried 61.3, carried +2.6, learnt ones added back 68.6; trained on 5 frames; fails on long hiding |
| DVIS-DAQ 2404.00086 | carried, then a pass over the whole clip | OVIS 53.7 to 57.1 |
| GenVIS 2211.08834 (web) | carried clip to clip | OVIS AP by frames per clip 1, 3, 5, 7: 33.0, 33.4, 31.3, 29.7; clips seen in training 1, 2, 5: 24.1, 27.4, 29.8; memory read by the same slot 33.4, by all 31.8 |
| NOVIS 2308.15266 (web) | one set for the clip | OVIS falls for clips over 4 frames; the authors blame the pixel decoder under big motion |
| VITA 2206.04403 (web) | one set for the video, reading each frame's tokens, not pixels | OVIS 19.6, short clips then linked 18.4 to 19.1 |
| StreamPETR 2303.11926 | carried in a memory | mAP by frames remembered 0, 1, 2, 4: .317, .394, .401, .402; streamed training frames 1, 4, 8, 12: about .32, .366, .402, .402 |

No paper read tests the three forms on one network.

Matching: first appearance, then kept (VidEoMT, DVIS++, MOTR); GenVIS, only new things matched and taken questions barred, 29.8 to 32.5; one match over the clip (VITA, NOVIS, 4RROW).

Image to video: 4DAnything 2612.02443 lets existing layers look across frames, no new layers, 4,000 steps at 1e-4 on 64 H100; VidEoMT trains the whole network with layer decay .6 and photos as fake videos 1:1; VITA with the photo part frozen 49.8 to 40.9; 4RROW halves the learning rate of old parts and pulls them weakly to their old values. Mesh4D starts the last layer of each added block at zero. TVTSv2 2305.14173 (snippet): zero start 34.5, random 31.2.

One shape and a pose per frame: 4DAnything, one thing at a time with its mask given, 8 frames trained, 32 tested, also scale and deformation per frame; Chamfer .184, SAM 3D frame by frame .213; saying the one shape as well gains almost nothing (.185 without). SAM 3D-Video 2612.12129: 5.5% of DTC frames flip, mostly near-symmetric things.

Not found: many things, each one shape and a pose per frame, in one pass; per slot over time against all at once; the loss to the nearest equal turn tested alone; keeping that chosen turn the same over frames.

## How a network is taught to build a real thing from a few simple shapes (30 Dec 2026)

Most grade the surface or solid the shapes make together, with no fixed split, from points of a whole object, straight on ShapeNet. No paper found teaches made-up blocks first and then real scans, scores the unseen side of primitives by itself, or names a collapse to near cubes.

| Paper | Taught by | Weights and numbers |
|---|---|---|
| SuperDec 2504.00992 | surface only | point to shape 1, shape to point 1, normals 1, fewer .1, exist .01; at most 16 shapes. 6 classes seen, 7 not: L2 .047 and .061 |
| SuperFlex 2607.01015 | solid and surface, started from SuperDec's weights | IoU of the union .2, surface distance cut at .05 3.2, overlap deeper than .05 5, fewer 1.26, exist .01; lr 3e-4. ShapeNet IoU .72 with 5.6 shapes, SuperDec .59 |
| SuperStream 2612.34795 | a teacher's shapes on the whole object, matched, compared by surface points and not by size and turn numbers | share of realistic ASE data 0, 14, 50, 100%: IoU on real ADT .251, .339, .351, .348 |
| SuperDyn 2611.39972 | SuperFlex's, more samples inside and on thin parts, 32 shapes | thin parts found .44 to .90; on Objaverse, not trained on, .43 to .91; builds come out fatter |
| Fine-to-Coarse Cuboid 2502.01855 | surface 1, volume both ways 10, few .001; 128 boxes squeezed to 7 | one network per class; IoU .519 |
| PrimitiveAnything 2505.04622 | copies people's own split, one shape after another | 120K things, 85% boxes; IoU .346 against .887 for fitting each mesh (SuperFit's table) |
| DeFormer 2309.12594 | one photo (ShapeNet renders) to 3 or 4 shapes, surface | one network per class |
| Robust Shape Fitting 2403.10452 | one real room photo, through a depth network, to boxes, taught by depth maps | its box solver is first trained on made-up data. Plain distance from point to box gives few, far too large boxes that hide the scene; it charges a point for a box standing in front of it |

What the loss test of SuperFlex says: surface alone IoU .59, 4% overlap, and the paper says it can leave gaps; IoU alone .74 but 32% overlap and surface L2 .124; with the surface term .72, 14%, about .050; with overlap too .72, 8%.

Sides not seen (SuperFlex, robust version): its own shapes on the whole object are the answer, kept when IoU is at least .8, and it learns to say them from partial points, plus IoU against the whole object. IoU on partial ASE objects: taught on whole objects .20, with hidden points .48, then ASE .54. Without the teacher's shapes, only the whole object: .47 and .53. From one photo it is SAM 3 masks, MoGe points, then the network: pictures only, no numbers.

Unseen kinds: SuperFlex holds .676 IoU on Toys4K, where 10% of things are of its training classes (measured by 2607.05568); its Chamfer on HumanPrim goes .078 to .089 outside those classes. SuperDec's authors blame one code for the whole object for the older networks' failure (.279 to .354), and credit features at each point.

Starting point: Superquadrics Revisited 1904.09970, on a 2D toy fit, finds the cut-off surface distance of the older boxes work falls into local minima and the uncut Chamfer does not. SuperFlex uses a cut one, but only after SuperDec's uncut stage.
