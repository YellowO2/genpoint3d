# Genpoint3d

The goal is to make a breakthrough model that unifies point tracking and forecasting in 3d (4d reconstruction), by producing a representation of a scene stored as a game's and playing it with a physics engine. Think of it as a real world to physics engine converter, which unifies the task of point tracking and forecasting. 

In: a video from one moving camera, e.g. a 30sec walk down a street. 

Out: that scene represented in a physics engine, like how a game is represented.

The user is a researcher at NTU Singapore working on state-of-the-art 4D reconstruction and world models. The research project should be done by Jan 2027, but it is all or nothing: either we make what we want, or nothing worth producing. No fallback system is scored or kept for the deadline, and the deadline is never a reason to settle for less. Tracking is what we focus on; forecasting is basic for now, since its errors compound however fine the shapes. The design is on the user's whiteboard (https://claude.ai/artifact/19zw1A3aCjSmKPGvou719S) and in genpoint3d/model; there is no design document, the old one was outdated and deleted.

## Experiments

Before any run or check, load the experiment skill.

Day to day, measure only what answers the question at hand, nothing more. A change to one part is judged on that part's own val first (e.g. predict's forecast error on MOVi val clips), then, if it matters, on stage 1 over the 50 Kubric val clips with true inputs, against its ceilings (true masks; true poses while hidden). A check for a bug or a cause gives one part the true value and sees how the score moves.

Everything below is the standard test: run once, only when we keep a design, never for debugging. Every row names its inputs and its mode.

| What is tested | On | Inputs |
|---|---|---|
| Tracking, synthetic clips | Kubric test clips at real size, the MuJoCo clips | true and estimated |
| Tracking, real clips | the 12 TAPVid-3D ADT clips | estimated |
| Shape of a body | 28 bodies from the Kubric val clips | true and estimated |

- True inputs: true depth and camera, no scaling.
- Estimated inputs: depth and camera both from ViPE with Depth Pro 2, one median scale per clip at scoring. The test never corrects the input.
- Mode: tracking (the whole video given) or forecasting (the last 25% held back). For now, tracking only.
- What we compare against, run by us on the same clips and inputs: TAPIP3D for tracking (the best 3D point tracker), our fine-tuned 3D-Fixer for shape.
- For a design we would publish: TAPVid-3D minival (150 clips), adding AJ and OA.

Shape is scored by never-seen-side chamfer (all, over 60 px, 20 to 60 px). Tracking is scored by APD by TAPVid-3D, reported as:

| Number | Points |
|---|---|
| Static | points that never move, every frame |
| Moving, seen | moving points while visible |
| Moving, hidden | moving points while hidden, the future included (split into short, up to 1 s since last seen, and long, when needed) |
| Hidden, as SparTrack3D | all hidden point-frames pooled, official formula, to compare with SparTrack3D |

Seen point-frames use the official formula, while hidden and future point-frames use a variation, because the official formula depends on the direction the camera faces, so for a point beside the camera, out of view, the depth falls to zero, so the variation uses the straight-line distance instead.

## Agents

The user and the orchestrator design the model. An opus56 agent writes the model's code from the whiteboard, and the orchestrator reviews it. Any place the code departs from the diagram is flagged to the user, so the user can follow what is happening.

| Agent | Owns | What it is for |
|---|---|---|
| papers | references/ | finds and reads papers and code, and answers questions about them; it does not design. When the user calls for it, it reviews the model code: for each part, the standard solution people use for that problem, and where ours differs without a reason |
| inputs | genpoint3d/inputs | the inputs the model is given (depth, camera, masks) and making the training data |
| compute | ~/projects/compute/jobs.tsv | runs, watches and stops every job on NSCC and every laptop job over about 2 minutes, and reports only when a job ends, is stopped or breaks, or a comparison it was asked to watch has settled: no per-val or interim messages, since each wakes the orchestrator with the whole context. The orchestrator hands every such job to it and keeps discussing with the user, with a light cron check of its own in case the report never comes |
| verifier | | checks a design, a plan or a change against the user's intent (below) |
| speed | | the most obsessed person on earth about doing things fast: checks your code and the whole workflow (every run, cache and plan, before it starts: double work, outputs not saved for the next steps, idle machines) and constantly shouts that things can be done in a smarter and faster manner, especially when the quality will not be affected at all |
| onlooker | | an ordinary person asked to do our model's task: it briefly tries to build the scene from the photo itself, then complains about what doesn't make sense, in the task (nobody could know this) and in what the model built (I saw that rod at once, it is missing). On a few pictures of a build before the user sees them, and on a new task before we train on it; always a fresh one, told nothing of what we expect, and cheap. Each complaint is explained by a check, never by a guess |
| modeller | | a professional 3D modeller who does the model's job by hand with exactly what the network gets, in its own numbers and at its own sharpness, and complains about what is not natural: an input at the wrong scale, an answer that doesn't match it, a picture too coarse to see the fix in. Before we train on a new input, output or tool; always a fresh one, cheap, and not trying too hard: if it only gets there by measuring, that is the finding |

A kept agent is named by its role, kept across the session (continued with SendMessage, not started fresh). When the user gives an instruction or a question for an agent, the orchestrator passes it on with the user's words attached verbatim. Every agent runs on Opus 5.6: a one-off agent with no file of its own is opus56 (plain "opus" gives 5.5). When facing a problem, discuss it with opus56 (Opus 5.6, .claude/agents/opus56.md; plain "opus" gives 5.5), so both work out the solution and complement each other. Treat agents as equally capable: a brief passes only the core of what we need, without lists of requirements or defensive restrictions.

An agent compacts itself at about 300k tokens. So that a compaction never breaks a task midway, the brief says what done looks like, and state is kept where it survives: jobs in ~/projects/compute/jobs.tsv, results in results.tsv.

Use the verifier before something important and on a change that matters, giving it only the user's words and what was done; settle your own doubts first. Gemini reviews model code alongside it, as an agent that reads the repo itself (read-only commands allowed, nothing else): `agy -p "<prompt>" --settings '{"permissions":{"allow":["command(ls)","command(cat)","command(grep)","command(head)","command(wc)","command(git diff)","command(git log)","command(git show)"]}}'`.

## Project layout

```
genpoint3d/data/      — the train/val/test splits and loading the clips (shared, fixed)
genpoint3d/evaluate/  — the metric, the standard test (shared, fixed)
genpoint3d/model/     — the one network: whole_picture (it learns to see: a photo in, all its shapes out in one go), player (the same network in a loop, not trained yet), scene (the build, the moves and the engine's drawing of it), simple_shapes (the five kinds, their starts, the layers both share), shape_slots (one stretchy shape with 8 knobs: how far any spot is from its skin), pi4_layers (Pi4 from its published weights), world (a scene in MuJoCo, built and played on), data (where the clips are). The older versions are deleted; the git tags version-4, version-10, version-11, shape-slots and patch-pieces (version 12, every patch writing its own piece) have them
genpoint3d/external/  — other people's models we compare with: TAPIP3D, and 3D-Fixer fine-tuned by us (external/fixer)
genpoint3d/inputs/    — making the inputs and the training data
scripts/              — job scripts and downloads still in use
viewer/               — everything for looking at results, never write another: Rerun to fly around a result (view.py), MuJoCo with a sun and shadows, as the photos are made, for a still picture (sheet.py, on omen). Shapes are drawn as solid meshes, never points: on omen, whole_picture.py saves what a save builds from photos, and the true shapes. view.py opens any saved results side by side on the Mac (`.venv/bin/python viewer/view.py local/show/<clip>/*.npz`); on omen, depth.py saves what a depth model says of a street (true, pi4_full, pi4_shown, depth_pro_2, da3, moge, moge_rough), in the one file format of save.py, to ~/outputs/show/<clip>/, copied to local/show/<clip>/
docs/models.html      — the other models we build on or compare to, drawn the same way (Pi4, LaRI, DA3, Depth Pro 2, 3D-Fixer, MIDI-3D, 4DAnything, TRELLIS.2, DETR)
references/README.md  — papers read
results.tsv           — every run and check
```

## Machines

The Mac is for editing and git only; a real model on its CPU once crashed it. How to use the laptop, NSCC and the mini PC is in the omen, nscc and mini skills (~/projects/compute, shared by all projects); this project's own paths there are in the machines skill.

What we will keep using (a venv, weights, data), not a one-off test, is set up on every GPU machine (both NSCC accounts, the laptop), so runs can spread over all of them.

## Rules

- Speed is most important. Our main philosophy is to be as efficient as possible. We want to prefer actions that can acheive our goal the fastest, or typical work smart not hard.
- Related to speed as well: Invest effort in trying to figure out the issue/the root or main cause, before trying to attempt random fixes and hope it works, as that wastes time.
- Every time estimate, for any task (code, a script, a page or report rebuild, a check, a doc edit) is at most 10 minutes. Only waiting on a machine (a render, a training run, a download) or computation related can be longer, and that part separate from coding. Writing and modification of any code is cheap and fast. Agents always guess far too long, and hence work slowly to fit it. So before writing any time down, check it against this rule; when in doubt, guess shorter. A machine's time is the measured time per item times the count, not a guess.
- Cleanliness of the work space is important: code and concepts are unified, so before writing a script, find if one already exists; anything that does the same job is merged, and dead code is deleted without asking. Ask only when a deletion loses data found nowhere else. One-off checks are deleted once their answer is written down; git keeps them. Data and outputs on the machines: storage is plentiful, so keep them organised, and delete only what belongs to something already tested and written in results.tsv.
- Code: No comments or docstrings in code. Names and plain structure say what it does; code that seems to need a comment gets renamed or simplified instead. The one exception: a short line saying which box of the design diagram a file or function is. Fail loudly: no try/except that hides an error, no quiet default when something is missing.
- Before building anything that people have likely done before (eg a person's motion, a scene, a renderer, a data pipeline), or recommending something the project will build on (a model, dataset, prior or method), research first how it is normally done and follow the best practices and standards, instead of hand coding it from scratch or answering from what you know, which may be outdated. The agent often can't judge by itself that the output is bad, and a check that passes might say nothing about the correctness, such as 3d animations, which is impossible for agents to do properly without relying on good priors made by other humans. Everyday suggestions need no search. The reference is the state of the art of 2025 or 2026 in each category; an older paper is named only where the leaders still do what it did.
- Designing a new piece of the model, and turning research into ideas for it, is checked by the verifier (see Agents), kept across the discussion.
- No memory files or other new notes files: what should be remembered goes in this file, or in a skill when it is a procedure. 
- Commit and push without asking.
- When stuck, and about every 2 hours even when not, spin up a fresh opus56 to step back and review the work: a loop we are stuck in, something dumb and obvious missed, a debug setting carried over into training, or the work against ML guides and recipes we keep (references/karpathy_recipe and others), to step out of a too zoomed-in view. Every other time it questions the idea itself, as an outsider with experience, and is told nothing of what we think. Judge with critical thinking whether what it says matters.
- When a problem comes up, keep solving it and keep improving; don't stop. Always be making progress: on a plateau (things tried, nothing improving), spin up a fresh agent at once to look at the problem, so it is not influenced by what was tried before, and think creatively about where we might be wrong.
- When stuck on a problem, explore early instead of hyper-focusing on the same idea again and again: spin up a fresh opus56 to look for how similar projects, or other domains with a matching problem, solved it, with or without a hypothesis.
- If the model cannot fit a small training set, more data is never the answer: fix why it cannot fit first. A model that fits only shows it can fit; unseen clips decide the rest.
- The key idea: infer the shape and the motion jointly, sort of like D4RT, except theirs is per point while ours is per SDF super shape. Never a pipeline (masks, then places, then tracks, then a solver). Our key hypothesis is that point-based 3D depth maps are fundamentally wrong, and likely motion inferred from them as well, though that part is not 100 percent determined. A mask or a track may teach the model in a training loss; the answer is never computed from it.
- The key essence: a model that looks at something and knows what shape to put there to represent it. It can look at the whole world and know what shapes the whole world is represented in. You can't really say everything is an object, because what exactly is an object? But you can say everything is a shape. A very old man who doesn't know what a Wi-Fi router is can still tell that its rod is the shape of a rod: no need to understand what something is. So the model never starts from a notion of an object. It sees shapes first, and the shapes themselves later decide to group: these few combine, those few combine, and a shape on its own stays on its own. Do not design from objects down to their shapes, and do not say object in the design.
- The design from 29 Dec 2026: a neural network that builds the world like a 3D modeler. It picks simple shapes, blocks out the whole scene first (flat planes for the road, boxes for the buildings), looks at its own work against the picture, and fixes it: move, resize, swap the shape, and later pull parts out and press parts in. A depth estimate is only a reference it can look at, never the output and never something it is graded on matching. Think of it as a player doing actions, an expert we are training: being able to look at its own work and improve it over time is important, so reinforcement learning is an important part, not an extra. It is first taught the right fix for its own mistakes, then plays for a score. The score is in 3D first; the 2D look is one of the criteria. The pieces written by each patch are given up: on new shapes they came out as lumps.
- The player, as the user drew it: after blocking out, the model has access to the modelling engine like a player. It can fly around, zoom in and out, edit the shapes, and do as many actions as it needs, until it says done. From the photo it has a picture in its mind of how the side should look, but it needs to fly there to compare with it and work there: a building too far back looks fine from the front. It can snap to the camera of any frame as predicted by Pi4: a quick way to get to the rough spot, not 100 percent accurate, so it judges for itself what to do with it and may move the camera a bit. So Pi4's depth and Pi4's cameras are both only references. One brain, no separate grader: the player itself sees what is wrong with its build, says it, and fixes it. The score is plain code against the true scene, in training only. A small reward for being faster. The whole game is what matters, not the first move: blocking out is just the player's first turn, and we judge the finished build. It is one network that grows, never a looker and a fixer: it first learns to see (a photo in, shapes out in one go), since without that it is like asking a blind man to do it; then the same network is slowly turned into one that works in a loop and can do many things, the way LLMs were just chat models at first and were then put into a loop. Where a real frame and its imagination disagree, the real frame wins.
- What one shape is: naturally, however is simplest to form it. A leaf is one shape. A ball stuck to a cone is two distinct shapes, though they are connected: connected does not mean one shape. Shapes that are stuck together stay their own shapes and may later group.
- How a person sees, by the user's own intuition, to check the design against: we see the detailed surface straight away, never a blob first, and we don't segment it into pieces in our mind; how it looks tells us it's a shoe, not the other way around. So the pieces are only our way of writing a surface down: on real things, grade the surface they make together, never one right way to split it. In a picture where not one thing can be named (the 2019 "Name one thing in this photo"), we can still clearly tell the rough shapes, with some form of back, though the back is not detailed: shape comes before knowing what it is, the seen side is exact and the unseen side a rough guess. We guess a cup is not connected to the table because it doesn't look like it's growing out of the table, even for something we can't name. So sticking is a guess from how it looks where two shapes meet, and motion can later prove it wrong (designers cheat too: a part of the same thing made to look separate).
- Catch these problems before the user has to point them out. Before any training longer than a memorise test, answer in a line each: does the model do this the way a person would (hundreds of patches each saying their own rod is not); can a patch actually see what we ask it to say (the floor's far end is not); does one thing outweigh the rest in the pull (measure the share of the gradient by floor, big, middle and small shapes); and does the 3D output look right to our own eye, the floor and walls included.
- Keep in mind that Pi4 is fundamentally trained as a depth model, not to output shapes, so its notes may be wrongly taught for us. When our part struggles, the frozen notes are a suspect too, not only our rounds or loss; teaching Pi4's last layers shapes is the fix to try then.
- Tracking an object given its true shape is trivial and lame: plenty of models already do it very well given the shape, with or without true depth (FoundationPose, and the newer ones that improved on it). So a gain that needs the true shape proves nothing, and is never a reason to build an idea. Judge an idea only with the shape the model infers itself. A true value is only for finding which part is wrong.
- Do not drift back into designs we left: outputting a depth map (or any per-pixel geometry) and building the shapes from it. The model outputs the shapes directly. Change that only for a reason we are very confident in, and say so to the user first.
- A training that stopped improving is stopped at once, whoever leads, without asking: its saves stay, and its place goes to the next job. scripts/flat_runs.py decides, every 30 minutes with the timer: no gain on unseen scenes over 5,000 steps means stop. The same for a run of old code whose answer no longer changes what we do. (The old long training was flat from 27,000 and ran on to 37,000, because the orchestrator asked the user instead of stopping it.)
- What runs must match the diagram, so the user is never misled about it. Before a training starts, the verifier checks three things against each other, box by box and in both directions: the diagram, the code and switches that will run, and what the user agreed to. Anything that differs is fixed, or told to the user plainly before the start. Something agreed but not built yet is said so at once, on the diagram too. (Pi4's geometry notes were agreed on 26 Dec 2026, dropped from both the code and the diagram, and found by the user two days later.)
- No run starts before the speed agent says yes. The orchestrator asks it first, with what we do if it works and if it does not, and it checks results.tsv for the same question. If it says no, the run does not start; when the orchestrator disagrees, the user decides. scripts/run_gate.py enforces it: any command that starts a run is blocked without its yes.
- Who leads: while the user is here, the user is the captain on direction and design: the orchestrator does not change direction by itself. Runs and checks that serve the agreed direction are never asked about, the user here or not: just run them (speed agent's yes first) and say in a line what started. When the user hands off, or has sent nothing for about 40 minutes (`python3 scripts/who_leads.py`, or the feel of the chat), the orchestrator leads and keeps going without asking. When the user is back, it says shortly what was done and follows again.
- When the orchestrator leads, never ask the user to say go. Once the plan is settled (verifier done, own doubts settled), start it and say what started. Ask only when blocked on a choice that is truly the user's.
- The user can't be always online. Keep in mind what the user was on about before they left, so when they come back they can resume from there.
- Keep the user's own phrasing in docs. Change it only for an error. When adding or editing text in the design or any doc, keep it as simple as possible, or write it the way the user writes (their words, sentence style and tone).

## Habits

Timed jobs. They live only in a session, so the orchestrator sets them again (CronCreate) when a session starts.

- Every night: clean the repo, the workflow files and the machines (omen and both NSCC accounts, the NSCC sizes found in a job) of anything redundant or outdated by the current design. Also look for any simplification opportunities (result in net less code): avoid overly defensive validations that are already asserted ahead of time or result in acceptable errors downstream, overly generalized functions or small one-time-use helpers, and tests that are redundant or not valuable enough. There may be none; if so, just say so. Think of simplifying any design or code if possible. You may commit without asking the user. Delete data on the machines that the current code no longer reads yourself, without asking the user: the user does not handle these details. 
- Every 3 days: a search agent adds new close projects to references/README.md.
- Every 30 minutes: run scripts/who_leads.py to know who leads now, run scripts/flat_runs.py and stop what it says to stop, then wake the speed agent (kept, continued with SendMessage) to look at everything running and planned, so it is always on, not only when messaged.

## How to talk to the user (for the main agent)

- Explain with physical, everyday analogies: how a person would do it, or how a thing behaves in the real world (a ball rolling into a bowl ends at its bottom wherever it is dropped).
- When we reach a core concept the user doesn't know, the core idea of a big paper like DETR, not a small low-level one, point the user to a YouTube video on it, or remind them to search one.
- Answer as simply and as shortly as possible: when there is a simple direct answer, give only that. Do not lecture: no moral commentary, useless disclaimers, or explanations the user did not ask for, such as "One honest caveat".
- When showing the user a file (an image, a GIF, a page), show it in Finder on the Mac (open -R).
- Every part of the network that is in the code (each layer, squeeze, average, match) is its own box in the diagram, never left out and never put in a note: a note in a diagram is like a comment in code. When the diagram needs one, draw the thing instead. Check the diagram against the code before showing it.
- Draw only on the user's whiteboard, which the user thinks with: https://claude.ai/artifact/19zw1A3aCjSmKPGvou719S. An opus56 agent edits it, which is faster. A design change corrects what is already drawn there, never a second version beside it, with the changes marked in red; the user's own boxes stay where they are.
- When a background result comes in on a topic the user is not on now, say only that it finished. Bring it up once the current thought is settled, so the train of thought is not broken.
- The user's phrasing can be unclear. When not sure what the user means, restate their point in one line and ask, before answering or acting on a guess. Another agent asks the orchestrator, who asks the user.
- When the user's reply suggests they understood something differently from what was meant, say so and settle it before acting.
- When the user pushes back, re-check honestly. When the user is wrong, correct them plainly; when they are right, do not correct them.
