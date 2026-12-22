# LaRI

Source: arXiv 2504.18424 (ICML 2026), KAUST, Google, TUM. Code, weights (object and scene models), training code and processed training data out at GitHub ruili3/lari and Hugging Face ruili3/LaRI; no licence file (checked 12 Dec 2026).

What it does

One image, whole frame, one feed-forward pass, plain regression: for every pixel, the ordered crossings of its camera ray with surfaces, as layered point maps. Layer 1 is the seen surface, deeper layers the hidden ones. A second network says how many layers are valid per pixel (the ray stopping index). No object masks, no cut-outs: the same recipe for objects and scenes.

Key numbers

- Network: ViT-Large backbone started from MoGe weights, a CNN regression head per layer; a separate ViT-Large for the stopping index (method, Networks).
- Training: object model on 16K Objaverse objects, 192K images; scene model on 3D-FRONT (108K images) and ScanNet++ (about 48K); batch 96 on 4 A100 80G, 512 x 512 (Experiments, Datasets; Table lari_data).
- All of GSO, canonical truth: LaRI chamfer 0.029, F 0.948 / 0.840 / 0.60; TRELLIS 0.027, 0.960 / 0.856 / 0.611. Scored in the camera's view, LaRI beats TRELLIS (F at 0.02 by 6%) (Sec. object-level comparison).
- Scenes (tab:multi_dataset_overview): seen surface on real SCRREAM chamfer 0.057, F 0.589 against MoGe 0.035, 0.786 (the weights it starts from); 3D-FRONT 0.050, 0.839 against 0.040, 0.788. Unseen far better than others.
- Scene training (scripts/train_scene.sh): start moge_full, 5 layers, batch 24 per GPU on 4 GPUs, rate 1e-5 to 1e-6, 100 epochs, 512 px, 3D-FRONT and ScanNet++ mixed.
- Pretraining ablation (Table pretrain): no pretrained weights is much worse; DINOv2 or DINOv3 weights are similar or better than MoGe's on objects, MoGe's better on scenes.

Quotes

- "reformulate unseen geometry estimation as a multi-layer regression problem" (intro)
- "pre-training is crucial to our method" (ablation)

For our design

A way to hold the whole shape with no per-object pass: the back of a thing is the next crossings along each pixel's ray. Regression of this form is not a blob: within a little of TRELLIS on GSO from 16K objects, because the answer is pinned to the ray. For us: a head on each tracked point giving the crossings behind it at its query frame; in the body's frame they ride the pose. Its Objaverse layers are released and could pre-train such a head. World Tracing (layered_geometry/) says regression loses where the back is ambiguous and LaRI's deep layers collapse.

Input and output, from the code (repo on omen ~/src/lari, read 21 Dec 2026)

- Output: camera-frame points per pixel and layer, invariant to one global scale on x, y, z and one shift on z only (Sec. loss function; src/utils/geometry.py scale_shift_inv_alignment_inverse). The head predicts x/z, y/z and log z per pixel (lari_model.py, remap 'exp'), so each pixel's ray is the network's own guess. demo.py flips the sign of the whole output.
- Camera seen in training: Objaverse rendered with a 35 mm lens on a 32 mm sensor, so focal 560 px at 512 px (field of view about 49 degrees), principal point at the centre; the only augmentation is a 16 px crop that shifts the principal point, plus colour jitter (src/datasets/objaverse.py, scripts/train_object.sh). Camera 1.5 to 2.2 from a unit-size object (zero123 script). recover_focal_shift is imported but not called at inference.
- Background: black. The RGBA renders are turned to RGB, which leaves the empty pixels black (objaverse.py: "from RGBA to RGB (black background)"). The gray in the paper (Sec. implementation) is the padding of indoor crops.
- Demo crop (tools.py removebg_crop): rembg cut-out on black, then a square 1.5 times the object's box, centred on it, cut only when the object covers under 10% of the image; then the long side resized to 512 and the short side padded gray; ImageNet normalisation.
- Masks: the object ray-stop model is a DINOv2 DinoSegModel with 4 layers (lari_obj_16k_seg.pth); the point model has 5, and the demo keeps the first 4.
- Per-layer accuracy falls as the layer number rises (appendix, per-layer table). Limitations: few points on surfaces parallel to the ray and between layers; deterministic, so it averages where the image says little (Sec. limitations).

How much was read

TeX: abstract, intro, method (networks, stopping index), datasets and training details, object-level comparison text, pretraining ablation; README of the repo. Appendix: data, evaluation and per-layer sections. Code: demo, tools, model head, Objaverse loader, loss alignment, training script. Scene tables and scene training script read 23 Dec 2026.
