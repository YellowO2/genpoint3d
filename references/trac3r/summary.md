# Trac3R

Source: Zhu and Posa (UPenn, UMich), arXiv 2611.39800, Nov 2026. TeX in source/.

What it does

One RGB frame, the visible mask, a metric depth map and K to the object's full mesh, already placed in the camera frame, metric (Sec. 4 setup). The masked depth is back-projected to points ("tracers") added to the first 128 of 512 shape tokens; the denoiser carries each tracer to its point on the canonical shape, a position head reads them, and a closed-form Umeyama Sim(3) fit gives the pose (x_cam = s R x_obj + t). Fine-tuned from Hunyuan3D-2.1 (VecSet 512x64, decoded on a 193^3 grid). Depth can be GT, sensor or MoGe-2 (scaled and shifted to a reference).

Numbers (authors' own; CD of the placed mesh to the placed GT mesh, so shape and pose together; median / mean)

- tab:synthetic, CD in % of object size, GT depth: Toys4K 2.26/2.79, GSO 2.77/3.44, OmniObject3D 3.02/3.68. SAM 3D 7.16/7.75, 7.51/8.13, 7.15/7.56. Pixal3D 2.41/2.85, 3.21/4.34, 3.16/3.97. ShapeR 2.42/2.86, 2.70/3.00, 3.12/3.76. Toys4K with MoGe-2 depth: Trac3R 2.62/3.28, Pixal3D 2.44/2.89, ShapeR 3.53/4.38, SAM 3D 7.16/7.83.
- tab:bop, sensor depth, objects in clutter, CD mm, YCB-V: Trac3R 4.68/5.85, Pixal3D 5.45/7.40, ShapeR 6.82/7.83, SAM 3D 7.59/11.36; GT mesh + FoundationPose 2.40/2.48 (not ranked). Trac3R best or near best on most of the 8 sets.
- tab:handal, MoGe-2 depth, CD mm and box AUC@25: Trac3R 7.10/9.70, 31.9; ShapeR 7.57/10.42, 30.5; Pixal3D 8.66/12.85, 25.6; SAM 3D 13.72/19.45, 16.2; Hunyuan3D-2.1 + FoundationPose 14.27/34.38, 18.6; GT mesh + FoundationPose 3.67/6.46, 56.5.
- tab:runtime, s per object on 20 GSO objects: Trac3R 2.75, CUPID 3.05, SAM 3D 4.96, Pixal3D 12.37, ShapeR 14.07, Hunyuan3D-2.1 + Reg. 27.35.

Code and weights

github.com/minghanz/Trac3R; HF minghanz/Trac3R, trac3r-60k.safetensors (4.0 GB, not gated) plus DINOv2-large. API: load_model(), observation.build(rgb, mask, depth_m, K), predict(model, cfg, [obs]); writes mesh_camera.ply (metres, OpenCV axes), mesh_object.ply and pose.json. Licence: Tencent Hunyuan 3D 2.1 Community (excludes EU, UK, South Korea). Run on an RTX PRO 6000; GPU memory not stated.

Limits

Shape only, no colour. No comparison with 3D-Fixer. Mesh, not a TRELLIS.2 cube. All numbers are the authors'.

For our design

Takes exactly stage 3's input (masked RGB, metric depth, K) and gives a metric mesh in the camera frame with its Sim(3), so no separate pose search.

How much was read

TeX: method, experiments, tab_synthetic, tab_bop, tab_handal, tab_runtime; repo README (18 Dec 2026).
