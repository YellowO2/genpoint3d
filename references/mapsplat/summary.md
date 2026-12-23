# MapSplat

Source: arXiv 2612.25145 (15 Dec 2026), CVPR style. Code meharkhurana03/mapsplat (pushed 18 Dec; Apache-2.0, training code and weights out, checked 23 Dec from its README and file list).

What it does

Turns a feed-forward geometry model (MapAnything, frozen encoder and multi-view transformer) into one that predicts surfaces hidden from the inputs ("2.6D"). Each pixel becomes a Gaussian: centre from the backbone's depth, plus a new DPT branch for scale, rotation and opacity. There is no per-point loss: the Gaussians are rendered to depth at the N input views and K held-out views with true cameras, and only the rendered depth is supervised, so they are free to move off the visible surface. Trained on ScanNet++ only, N = K = 4, held-out views at least 80% covisible with the inputs.

Key numbers

- Non-covisible pixels of held-out views, median scale (tab covis_split): AbsRel 0.37, inliers at 1.03 22.5%, against its MapAnything backbone 0.95, 0.9% and VGGT 0.97, 1.0%. On ScanNet++ hidden 0.11 against visible 0.09.
- Covisible pixels: 0.11 against MapAnything 0.13; visible geometry improves, not degrades.
- Which part to train (tab ablation, AbsRel over all views): heads only 0.12; plus the multi-view transformer 0.15; plus the encoder 0.17.
- Feed-forward Gaussian models on a geometry backbone (AnySplat, YoNoSplat, ZipSplat) are worse than their own backbones even on visible pixels.
- 10K iterations, 4 A6000, batch 8; head lr 5e-5, old heads 1e-6.

Loss and recipe (sec 3 Loss, Implementation details; supplement Training Details)

- Depth rendered by alpha compositing (gsplat) at all N + K = 8 views, true cameras. Loss per view: f(x) = x/|x| log(1+|x|) on depth, robust loss (shape 0.5, scale 0.25) on depth normalised by its mean, as MapAnything; plus multi-scale gradient matching, weight 0.04. No per-Gaussian depth loss; no distance or edge weighting beyond the log and the gradient term.
- Surfaces no view sees: never supervised; held-out views picked at least 80% covisible with the inputs, so the target is "just beyond the visible surface". Gaussian scale = 1e-3 softplus(s) d, clamped at 0.3; opacity from a density by AnySplat's CDF mapping.
- 10K iterations, 32 sets per iteration (4 A6000, 8 per GPU); 10% linear warmup then half cosine; Gaussian branch 5e-5 to 2e-5, old heads 1e-6 to 1e-7; ScanNet++ v2 only.
- No ablation of a per-pixel loss against the rendered loss, nor of K; the only evidence is the backbone (per-pixel trained) against MapSplat.

Quotes

- "the 2.5D limitation of prior work is a property of the training objective" (conclusion)
- "every geometry predictor ... fails catastrophically on non-covisible surfaces" (sec 4.3)

For our design

- The closest published version of our pi4_layers idea: a frozen trunk taught to give geometry behind the visible surface by changing only the loss. Its training signal is a render from another view, not a layer target per pixel, so it needs no hidden-surface labels, only depth from more views; Kubric and MuJoCo clips give those views for free.
- Its ablation says keep the trunk frozen and train the heads: tuning the trunk made it worse. A direct prior for whether pi4_layers should tune Pi4.
- Limit: it stays in the 80% covisible regime on purpose; fully unseen backs it leaves to generative models. Our fused back surfaces are the hard case it skips.

Read: method, experiments, main table, ablation, discussion; supplement (22 Dec). Not read: code.
