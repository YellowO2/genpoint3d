# Co-op

arXiv 2503.17731, CVPR 2025. Unseen-object 6D pose from one RGB image and a CAD model. Templates for a coarse pose, then a flow refiner by render and compare, then a selection model. No code. Best RGB-only entry on BOP Classic-Core unseen (0.682).

## Refiner (sec/3_method.tex, sec/X_suppl.tex)

- Compare: query crop and render go through a CroCo ViT-L encoder and ViT-B decoder (cross-view attention between the two), plus a DPT head for per-pixel output (3_method l.76-80, 200). Not a correlation volume.
- Output: flow from render to query as a Laplace distribution (mean, scale), a certainty (is the render pixel visible in the query) and a sensitivity learned from the pose loss; weight = certainty x sensitivity x P(flow within R) (l.91-114).
- Pose: render pixels lifted by the render's depth, a weighted reprojection error solved by 3 LM steps then one differentiable Gauss-Newton step (l.117-147). At test only correspondences with certainty at least 0.5 are kept (X_suppl l.77-78).
- Crop 256x256 for refiner and selector, 224 for coarse (l.203). Renderer Panda3D (X_suppl l.13).
- Training noise: Gaussian, std (0.01, 0.01, 0.05) on translation, 15 deg per Euler axis (l.184).
- Loss: flow NLL + 5 certainty BCE + 20 pose (disentangled point matching, as GenFlow) (l.239-262).
- AdamW, lr 2e-5 to 2e-6 after 250 of 450 epochs, 50 warmup epochs, batch 32, 8 A100, about 3 days (X_suppl l.14-33).

## Numbers (tables/main_result.tex, tables/ablation.tex)

Same GigaPose start, one hypothesis, BOP 7-core mean AR: MegaPose refiner 54.7, GenFlow 56.8, Co-op refiner 58.3 (rows 9, 11, 12). Full Co-op 64.0 at 1.85 s per image. Ablation: no CroCo pretraining 64.0 to 61.2; GenFlow's head and loss instead of probabilistic flow 64.0 to 63.3. So most of the refiner gain is the pretrained cross-view backbone.

Read: method, experiments, supplement, the two tables.
