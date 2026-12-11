# Design

A real world to game engine converter, which unifies point tracking and forecasting in 3d.

**Input:** a video from one moving camera (no depth, no camera path), e.g. one-minute walk down a street.

**Output:** that scene as a world in a physics engine, like how a game is represented.

All things the same, the faster or the more optimised the system is, the better it is. It would be great if it could be something usable in real time eventually.

The essence is a model that understands physics and how 3D things look in the real world, and uses this all the time to complete and correct the point tracking. A hidden frame and a future frame are the same to it: a frame with no image.

The model keeps one understanding of the scene which it improves upon as it watches. The moment it finds a thing, it imagines it as a whole, then new frame corrects that imagination if needed, while not trusting the visible points fully either, since real depth is noisy. Shape, physics and tracking all join together in this one understanding.


## Architecture

```
video
  │
  ▼
1 Camera and depth (ViPE with Depth Pro 2)
  │
  ▼
2 The model, frame by frame
  │    find:  when a new thing is clear enough, add it as a body with its whole shape imagined; split one when its parts move apart, joined by a joint
  │    play:  coded physics moves each body a frame on
  │    look:  compare what it expects to see with the frame; correct pose, speed and shape
  │    fix:   revise the last few frames' poses
  ▼
bodies: shape, motion (seen, hidden, future), properties, joints
  │
  ├──► point tracks, read off the bodies
  └──► the world in the engine's format
```

## Building the model concretely

This is a proposed way to build it after referencing 4d anything loosely. This is just an attempt to propose. Not a model answer. Also not fully sequential.

1.start from an image to 3d prior. we want to first allow it to represent across time (4d). So it has to infer how everything moves also besides just how they are shaped.  The prior needs to know where each object is:can consider start with masks from SAM 3 as an input, later the network finds bodies itself. Floor, walls and the rest of the street are one static body, taken mostly from depth. Speed at frame 1 is unknown from one image, so it starts as a guess. 
2. but in 4d, things move, such as a nunchuck being able to swing around. So we need the generated object to maintaince one object yet still change and move. We can perhaps do this by allowing it to split into more bodies while having joints/constraints. we can have the model learn to do this at the start (prior understanding of a nunchuck), and also futher infer from how the object moves from the image or some means.
3. Have a way to have an internal representation across frames, probably by passing the output back as input next frame.
4. for each new frame, there is new image + depth, the model can use that to decide if each rigid shape should change, and be corrected.
5. Add physics before each look. The models physics moves each body first, and the network corrects the acceleration. This is what carries objects through hidden frames.
6. Some kind of quick way to fix earlier frames motion via perhaps a backward pass or whatever thats fastest yet decent. Specifically, this probbaly doesnt need add shape fixing and only motion fixing, because shape (the tiniest rigid component) alr applies to every past frame and all we need is correct motion to reconstruct. this is probably something basic like letting current frames acceleration/velocity correct previous or correct each other if needed. How its done need thinking and test. 
7. Forecast. After the video ends, keep playing with no images. Things that move by themselves keep doing what they were doing; guessing real intent (like what the human is planning to do hence move) can be for later, and is probably hard.

**Output:**
```
bodies
  points                  seen and never-seen, in its own frame
  feature vector          what it is and how it looks
  motion                  per frame, the future included
    position
    rotation
    speed
    spin
    solver memory         zero at a scene's first frame
      acceleration        forces divided by mass, as the network says
      spin acceleration
  properties              mass, friction, bounciness, colour, static or not
  mesh                    its surface, the unseen side included, cut into convex pieces; for the engine, drawing and query rays
joints                    one per pair of bodies that are connected, eg held by a hand, a door hinge, a nunchuck
  parts                   which two bodies, and where they connect
  axes                    each of the 6 (3 move, 3 turn) is locked, limited or free
  motor                   optional target per axis, for things a person controls
  when                    when it is on, eg only while held
skin                      for jointed bodies that bend, eg a person: a mesh whose points follow the nearby bodies by weights, bound at rest pose like a game's skinned mesh; for drawing and query rays
```

The walls and ground don't need to be completed: their fused depth is meshed as it is, filling holes only where seen surface surrounds them.

## Output and testing

Here is some explanation of how its outputs work. For example, how is query points track then obtained to be scored for our point tracking and forecasting task? Since we have the physics representation, we can simply cast each query pixel's ray into the world at its query frame; the body it hits carries the point through every frame, hidden and future ones included.

## Training

Spans of a body, whole bodies and the future are hidden, and the network predicts them. MuJoCo clips give the exact truth. Real video trains it too: the model plays forward, and the next frames show what happened.

## Not for now

Cloth, liquid and things that break.
