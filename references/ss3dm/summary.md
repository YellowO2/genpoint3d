# SS3DM

Source: arXiv 2410.21739 (NeurIPS 2024), TeX in source/. Read: data parts, the Hugging Face file list, the part names of the Town02 mesh.

CARLA streets with the mesh: 8 towns as OBJ (1.0 to 6.6 GB each), 28 drives, 81K pictures from 6 cameras, depth, instance masks. Not gated, 166.9 GB; the card says CC BY-NC-ND 4.0, the paper CC BY 4.0.

The meshes keep each thing apart by name: Town02 has about 3,200 named parts at full detail (road and sidewalk tiles, electric poles, street lights, bollards, benches, traffic lights), some things split over several parts, with coarser copies beside them to drop.

For us: the quickest street truth that is meshes, not depth. Its shapes still have to be made from the meshes. How the names in the mesh line up with the instance masks was not checked.
