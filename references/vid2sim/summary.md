# Vid2Sim

Source: arXiv 2501.06693, TeX in source/. Code: github.com/Vid2Sim/Vid2Sim (not checked whether official).

What it does

A hand-held video of an urban walk becomes a Unity environment for training navigation agents.

Static scene

- Gaussians (2DGS style) with Depth Anything V2 depth and normals as supervision render the look.
- A TSDF mesh exported from the Gaussians is the invisible collider; floaters near the ground are culled.
- Navigation success 81-82% against 48.8% for a mesh-only baseline.
