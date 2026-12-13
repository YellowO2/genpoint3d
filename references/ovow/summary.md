# OVOW

Source: arXiv 2606.31388 (ECCV 2026). Code github.com/yisuanwang/OVOW, pushed 10 Sep 2026: setup scripts, download_ckpts.sh, smoke tests. Own code MIT; it pulls FoundationPose (NVIDIA non-commercial), SpaTrackerV2 (CC BY-NC), Motion324 (CC BY-NC-SA), SAM 3 (SAM Licence). About 40 GB VRAM, 55 GB of weights (repo README, checked by a search agent 13 Dec 2026).

What it does

Training-free chain from one video to a simulation-ready scene: Qwen3-VL names every object on 3 keyframes and labels it static, rigid or deformable; SAM 3 segments each name in every frame; FLUX.2 amodal inpainting plus Hi3DGen make each mesh; RoMa v2 and PnP fix scale; FoundationPose registers at an anchor frame and tracks both ways, "falling back to full re-registration when tracking fails" (Sec. 3.3); VGGT for scene geometry; Blender assembles a GLB with contacts.

Key numbers

- OVOW-4D-Scene-Bench (120 synthetic Blender scenes, 3 to 5 Objaverse objects, at least one moving rigidly on a procedural 6-DoF path): Scene-IoU-OBB 0.440, Object-IoU 0.210, 3.35 s per frame (Sec. 4, results text). Baselines are single-image methods (CAST, SAM 3D, MIDI, SceneGen) run on 7 frames.
- No pose or tracking metric (no ADD, no point tracks). README: about 19 to 22 min for a 108-frame clip.

Quotes

- "We apply mask-gated inputs (zeroing RGB/depth outside M) to focus registration" (Sec. 3.3)
- "Motion blur and severe lighting changes can also degrade pose tracking" (supplement, limits)

For our design

The ready-made version of our task as a pipeline: no masks given (the VLM names objects, SAM 3 masks them every frame), a whole mesh per object, a pose per frame, a physics scene out. Its tracking is FoundationPose from the last pose with per-frame masks and re-registration on failure; untested on fast or thrown objects, and objects the VLM does not name are lost. The obvious reference to run on our clips.

How much was read

TeX: abstract, method Sec. 3 (decomposition, scale, tracking), experiment setup and results text. Not read: deformable branch, physics assembly in detail, supplement tables.
