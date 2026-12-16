# COG4D (Beyond Observed Surfaces)

Source: arXiv 2612.22443 (14 Dec 2026). Code promised at yanglei18/COG4D (empty on 16 Dec); project page yanglei18.github.io/COG4D-project.

What it does

RGB video plus object queries to a scene of persistent objects: each object is one completed canonical mesh, one scale and a pose per frame, beside a static environment. No training: pi^3 for point maps and cameras, SAM 3 masks per track, SAM 3D completes each object once from its best frame, MASt3R matches the masked frame against renders of the completed mesh, and each match is lifted to a 3D pair (mesh point, scene point). A track-level fit then solves one scale and all poses together, robust weighted point-to-point cost plus a penalty on changes in velocity and angular velocity, alternating with picking one of K render views per frame.

Key numbers

- Multi-Object Dataset (7 clips from 4DPM), F-score, object-aligned at 1 cm / scene-grounded at 3 cm (tab:multi_object_results): COG4D 0.917 / 0.894; 4DPM 0.795 / 0.730; Trace Anything 0.482 / 0.669; St4RTrack 0.463 / 0.461.
- RH20T, 100 clips (tab:rh20t_results): COG4D 0.910 / 0.895; 4DPM 0.838 / 0.561.
- Ablation, scene-grounded F (tab:framework_analysis): observed pi^3 points 0.472; plus completed mesh 0.601; plus per-frame fit 0.677; plus track-level joint fit 0.894.

Quotes

- "one prior-completed canonical geometry, one scene-relative scale, and time-varying poses" (abstract)
- "grounding means geometric registration ... it does not impose contact" (Sec. 3.4)

For our design

- The same object state we want (shape, scale, pose per frame), built as a chain of frozen models; a direct reference for our shape and pose outputs on real clips, if the code comes.
- Matching the frame against a render of the completed object, then fitting from weighted 3D pairs, is our anchor step; fitting all frames together with a smooth-motion term was worth 0.677 to 0.894. Supports a track-level or windowed fit over a per-frame one.
- No tracking score (no APD), no hidden-side test of its own, no physics.

Read: method and experiments in main.tex, supplement notation table. Not read: V2X-Real tables, protocol appendix in full.
