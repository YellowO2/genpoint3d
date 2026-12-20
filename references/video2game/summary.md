# Video2Game

Source: arXiv 2404.09833, TeX in source/. Code: github.com/video2game/video2game.

What it does

A video of a scene becomes a playable web game: a NeRF baked by marching cubes into a mesh, PyBullet for physics, Three.js for rendering.

Static scene

- Entities are cut out by semantics or a box; the rest is background.
- Colliders: box, sphere, convex polygon or triangle mesh; the background uses convex polygons.
- No numbers for the physics.
