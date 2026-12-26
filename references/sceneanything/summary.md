# SceneAnything

Source: arXiv 2611.25340, TeX in source/. Code "will release". Read: method, setup, results text, limits; not the supplement.

Real and generated video, indoor and outdoor, to a Blender scene with moving rigid things. Lyra 2 cameras and depth, SAM 3.1 and Mask2Former masks. Each thing is a simple recipe, a fitted instance or built part by part, kept only if its median outline IoU over the video is at least 0.6. A change is kept only if blind judges prefer it.

Numbers: LPIPS 0.51 and DINOv3 similarity 0.76 on 30 scenes, Opus 5.5 alone 0.66 and 0.55 (section Results). Against video-to-3D methods, 10 scenes: LPIPS 0.50, best other 0.56. USD 18 to 111 of output tokens a scene. No geometry error in the parts read. Shown moving things follow their masks at median IoU 0.89 to 0.98.

Limits: people not attempted; unseen sides plausible only; built on imperfect cameras, masks and depth.

For us: the nearest to our goal by scope (outdoor video, moving things), but judged by looks.
