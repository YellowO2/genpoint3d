# Asset Harvester (2604.18468, NVIDIA, 2026)

What it does: one or a few crops of an object from a driving log to 16 made-up views to a whole 3D object as Gaussians, not a mesh.

Numbers: picked over SAM 3D 57.3% of the time (people 65.2, cars 58.5, other things 46.1, so it loses there), over TRELLIS 72.9%. Scores compare pictures; no shape error.

Classes: people, riders, cars, commercial vehicles, other (trailers, bins, golf carts, machines). Poles and signs are not listed.

Code Apache-2.0, github NVIDIA/asset-harvester; weights open, NVIDIA Open Model License; about 16 GB of GPU memory, less with offload.

Read: tables, code readme.
