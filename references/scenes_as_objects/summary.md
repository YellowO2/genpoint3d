# Scenes as Objects, Not Primitives

Source: arXiv 2606.29513 (NeurIPS 2026). TeX in source/. Repo yoomimi/instok3d (contents and licence not checked).

What it does

2 or 8 unposed images to groups: one token per object plus anchor tokens that each decode to 3D Gaussians, trained by rendering colour and instance masks. Anchors are picked from frozen VGGT's point map (3.1, token group initialization).

Key numbers

Training colour and grouping together against one after the other: segmentation AP 0.193 against 0.032 (tab:ablation_joint). Fewer than 100 groups a scene. 2-view training about 20 hours on 4 A6000.

For our design

Objects are the scene's units and the picture is rendered from them, but their places come from VGGT's points first: object from depth. No whole shapes, no shape prior, static indoor scenes, no depth numbers seen.

How much was read

TeX: abstract, method, ablation, by search. Not read: tables in full, repo.
