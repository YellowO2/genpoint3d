# Design

This describes a general idea of the model design. None of it is final. Voice out if an idea here looks wrong or weaker.

## Goal

Track points through a video in 3D, and say where they are even when they cannot be seen: in the end, a 3D world model of the scene. Tracking and forecasting are one thing, not two: placing a point while it is hidden during tracking is the same as forecasting it.

## The design

A model that imagines the world with a physics engine as its tool: it keeps the world stored as a game's, the engine plays it, and the model corrects it as it sees more. Whatever a physics engine does, the engine here does. The test of what is stored: the video could be drawn again from it.

What is stored:

- A body is a thing, the floor and walls too. As a physics engine splits a body, it has two parts:
  - What it is, which stays: one description (what kind of thing, its look, fixed or free, how heavy, how bouncy, how stiff), its points and the bars between them, which are its shape.
  - What it does now, which changes every frame: where it is, how it is turned, its speed and its spin, and of a thing that moves by itself (a person, a dog, a car) its own push. Forces are not stored: the engine works them out each step from these.
- A point is a place on a body. It has its body, where on the body it is, and whether it is seen now. A point a frame gave also keeps the look of its spot, for finding that spot again. A body's points are as a game's mesh: the few its shape needs.
- A bar joins two nearby points of a body. Three joined points are a wall, so the bars are the body's whole shape, and each is the engine's constraint holding the two points apart as they are (stiff bars a stiff body, bars that give a soft one).
- The camera, and the light.

How it runs:

As a person would rebuild a video's scene in a physics engine: guess the scene from the first frame, press play, compare with the next frame, correct the guess, again each frame.

1. A body is imagined the moment it is first seen, and built up as more of it is seen, as a person modelling it might finish it only by frame 10. A part first seen late is a place on the body, so its path in the earlier frames is the body's path played back. What it is comes out good, as a person knows what such things look like, but what is still unseen stays a guess, the hard part: the model needs a prior for what is at the back. What it does now comes out rough: one frame says little of speed, as a video that starts with a ball already thrown.
2. Each frame after, the engine plays the stored world one frame on, and the model compares that with what it sees and corrects it: what each body does now, every frame; what it is, when something new of it is seen (a point when what is seen says it is elsewhere). A point is added only where nothing was imagined; the model chooses where.
3. The engine does the rest: gravity, inertia, finding where bodies touch, the push that stops them there (a hand in the world hitting a ball pushes it), a stiff body keeping its shape, keeping what is out of view.
4. The engine cannot know a thing's own push, why a hand or a dog moves: the model guesses it, and keeps guessing it while the thing is out of view, as forecasting. A ball out of view is the engine's alone. What was never seen cannot be built: the model corrects what it does see instead (a ball pushed from out of view: its speed).
5. Any frame, past or future, is the stored world played. A point someone asks to track is a place on a wall of its body.

The model is offered these to learn to use; nothing is enforced on its answer.

Not built yet: the engine using the bars (they are said and kept, between imagined points), an asked point read off its body's walls (the same as its place on the body while bodies are rigid), the light. Until the engine uses the bars, the model says where two bodies touch and how far they hold and grip there. The loss is still separate parts (track.py), not yet the one state loss below. The model corrects points and each body's pose is fitted to them; speed and spin are not corrected, only taken as the change of pose between frames; there is no own push.

Open, to settle with the user at a high level first, then research part by part (research agents, cheap laptop tests), then discuss again:

- The end goal's behaviour. A draft to correct: an ordinary one-camera video in, nothing else (no depth, no camera path); out, for every frame and for frames ahead as far as physics can tell, each object as a whole 3D shape with where it is and how it moves, any asked point in 3D seen or hidden, and the camera's path; frame by frame as the video comes in; rigid objects first, people and animals later.
- How the model looks at a frame and compares it with the stored world.
- How a new body is found and told apart from the rest.
- How the model gives its correction (new values, changes, or pushes), and how sure it is of what it sees against what the engine played. Most current work: the engine's guess plus a trust times the gap (references/README.md).
- The camera: an input, or worked out by the model.
- Which engine.
- The prior for what is at the back: a pretrained shape code as a layer inside the model; the shortlist is in references/README.md.
- The training data. Kubric scenes are about 10 times real size (every object resized to 0.75-3 units, camera 6-12 units away, 12 fps), look synthetic and have nothing that moves by itself; the data should have real looks, real sizes and gravity, every point's true 3D place hidden ones included with full shapes, physics labels, things that move by themselves, thousands of clips with a usable licence.
- The depth model: Depth Pro 2 in video mode, from a 50-clip check (results.tsv, compare_depth).

## How it learns

On synthetic clips (Kubric) for now; other synthetic and real data later. The loss is the stored world against the true one (each body's description, points and bars against its object's), with the tracked points' positions. Training runs exactly as testing does: the same points, the same adding, the same inputs, or the model learns a situation it will never meet. The depth is a depth model's (Depth Anything 3), never the true one, as a real video comes with none: noisy, its size off, smeared at edges, flickering frame to frame. Every check runs on it; true depth only as the best case beside it.

## How it is judged

The standard test in AGENTS.md: APD as TAPVid-3D defines it, on the points asked; the points the model adds are not scored.

## Later

- Asleep bodies skipped as a game engine skips them: one at rest or fixed costs nothing; one moving unseen keeps being stepped, without the image.
- The model's range, as a game's simulation distance: a body farther than it from the camera is neither stepped nor looked at; it stays stored as it was until the camera comes near again.
- Rigid parts within an object (limbs), as a robot simulator has them: a joint is two parts always held together at one place, and the model says how hard each joint turns (a turning push, not yet in the engine).
- The stored world rendered back into the video and compared with it, as CycleGAN's cycle: the model then learns by itself how many points, what look and what physics the scene needs to come out the same. Needs the light, and a body's look as a texture on its walls.
- A ready shape model as a hint for a body's unseen side, set aside: TripoSR knows a little (triposr_shape_prior), most on large, well-seen objects, so a picture more like its own training pictures, or its inner features, may do better. Others found: ShapeR, TRELLIS, SAM 3D Objects.
- Closest work, to read fully: VideoPhysEdit (arXiv 2609.35134, code out), a rigid-body scene rebuilt from a video as meshes, collision shapes, camera, physical parameters and per-frame states, fitted per video; OVOW (ECCV 2026), one video to a mesh world for a physics engine from chained ready-made models. Feed-forward but single soft objects: ReconPhys, MatPhys, PhysGM. None is one trained model with the engine inside, scored on tracking.
- Speed, when we need it: search the current research on speeding up first. One seen: Spark3R (arXiv 2605.06270), attention over many frames up to 28 times faster with no retraining, by merging alike tokens that ask and dropping tokens that are asked.
- Confidence as CoTracker3's.
- SAM 3 masks and V-JEPA 2.1 (arXiv 2603.14482, better per-patch features than V-JEPA 2) as extra inputs.
- Real frame rates in training.
- More data: PointOdyssey, SynthVerse, soft bodies.
- A long run once the design settles.
- The code's folders and files laid out as the design diagram's boxes (the visual-code skill), once the new design is drawn and we see if it fits.
