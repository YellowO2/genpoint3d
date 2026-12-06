# Design

## Architecture

```
video
  │
  ▼
1 Look (ready parts) ── each asked point's pixel and whether it is seen; depth and camera for the clip; masks
  │
  ▼
2 World of bodies ──── one world frame; the room is one still body; each thing a rigid body
  │                    (whole shape, pose and speed per frame, mode, material)
  ▼
3 Fit to the pixels ── group points into bodies; place still points; fit moving bodies' shape and poses;
  │                    clean each body's seen points and guess its unseen side, each point with a confidence
  │
  ▼
4 Answer each point ── read off its body, placed by why it is hidden ──► points: seen, hidden, ahead
  │
  │  body free and unseen
  ▼
5 Engine ───────────── plays the body in several versions; the frame it is seen again picks one
                       and the leftover is blended over the hidden frames

6 Learned parts (grouping, mode, trust, legal state, shape prior) sit inside 3 and 5.
Output: the world of bodies itself, as an engine world a player could play on.
```

## Parts

1. Look. Ready parts, no new SLAM.
   - Points: a ready tracker gives each asked point's pixel per frame and whether it is seen (TAPIP3D now, ours later).
   - Depth and camera: one model run over the whole clip (VGGT-Omega on NSCC; ViPE or VGGT-Long on the laptop).
   - Masks: SAM 3, as the first guess of bodies.
   - Its output is rough. Part 3 and the shape prior bring it to depth within about 1% (near things too), the camera within about 0.5 degree and 1-3 cm over a clip, pixels on moving things within about 2 px.

2. World of bodies.
   - One world frame, with the camera's path in it. The room is one fixed body.
   - Each thing is a rigid body: its points' places on it, a pose and a speed per frame, a mode (still, carried, free, driven) and, if free, a material.
   - A point is a label: its body, its place on the body, and a small learned offset for parts that bend. It may change body when the video says so.

3. Fit to the pixels. The pixels are trusted; depth is only a loose hint.
   - Grouping: a point is still if one place fits all its sightings; moving points whose distances stay fixed form one body (masks first, learned later).
   - Still points: each gets the one place that fits all its sightings. A sighting is a needle along its ray: tight across it (σ = z·2 px / f), loose along it (σ = 3% of z, robust weight). Still if the median reprojection error is under 6 px over at least 10 sightings. The place is the answer in seen frames too.
   - Moving bodies: each point one place on its body; the body's shape and its pose in every frame fitted together to all the pixels, robustly. Depth gets a free scale per frame, so it sets only the body's size. While a body rests, its pose is tied to one place.
   - Whole shape, by the shape prior: each body's shape is a filled-or-empty field in its own frame, a 64^3 grid of inside-chances read anywhere by trilinear lookup.
     - Network: TRELLIS's sparse-structure stage inside our model (its grid encoder and decoder and the flow model on top; no surface stage), started from 3D-Fixer's weights for that stage, with two extra input channels: cells the body's seen points fill, and cells a ray shows empty.
     - Several samples give the body's shape spread for the engine's versions; where they agree is the confidence.
     - Points are read off the field's surface, each with its confidence. A seen point's cleaned depth is where its ray crosses the surface.
     - The size comes from our points, not from the shape prior.
     - No state over time: rerun on the gathered points when more of the body has been seen, and when it goes free and unseen.
     - Fine-tuned with the inside/outside loss through the decoder, on Objaverse-size mesh sets rendered once into partial views and cached, our depth and pose errors added at load time, the grid box set by a fixed rule from the seen points. Tested on held-out kinds and ADT's scans. Fits 8 GB for checks and one A100 for training; tunes in hours.
     - The engine gets the field's inside as convex pieces.

4. Answer each point, by why it is hidden.
   - Seen, or its body partly seen: read off the body's fitted pose.
   - Body unseen and still: its fixed place.
   - Body unseen between two sightings: between the two poses.
   - Body unseen and free: played by the engine (5).
   - Carried: with its carrier (later). Moving by itself: by its drive (later).

5. Engine and seen again.
   - An unseen free body is played in several versions, from the spread of its state and of its shape.
   - The frame where it is seen again picks the version; the leftover gap is blended over the hidden frames.
   - The picked versions correct the body's state, shape and material, and new versions are tried near them (a particle filter with the engine as the motion model).
   - PyBullet on the laptop, MuJoCo Warp on NSCC.

6. Learned parts, kept small. Not yet designed in detail.
   - Grouping, mode, the trust at correction, a step that makes a corrected state legal (no body inside another) before the engine plays it, and the shape prior (part 3).
   - Trained on its own corrected states, not only true ones.

## Training

- The learned parts train on synthetic clips with every body's true state and every point's true place, hidden ones included: PointOdyssey, Dynamic Replica and Syn4D for grouping and modes; Kubric at real size for free bodies.
- Training runs as testing does: the same ready parts, depth from a depth model, never the true one.
