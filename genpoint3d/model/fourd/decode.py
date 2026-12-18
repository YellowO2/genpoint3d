# stage 3's decoder box: each object's cube to its mesh and colours (TRELLIS.2's shape and colour decoders), in gso_coloured's unit frame, so correct draws it in place of the true mesh
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

import trellis2.models as models
from trellis2.representations.mesh.base import MeshWithVoxel
from genpoint3d.inputs.trellis_cubes import CKPTS, CUBES, RES, sparse

DECODED = Path.home() / "scratch" / "cache" / "gso_decoded"
FACES = 200_000


def decoded(shape_decoder, colour_decoder, cube):
    meshes, subs = shape_decoder(sparse(torch.from_numpy(cube["shape"]), cube["coords"]), return_subs=True)
    voxels = colour_decoder(sparse(torch.from_numpy(cube["colour"]), cube["coords"]), guide_subs=subs) * 0.5 + 0.5
    del subs
    torch.cuda.empty_cache()
    mesh = meshes[0]
    mesh.simplify(FACES)
    coloured = MeshWithVoxel(mesh.vertices, mesh.faces, [-0.5] * 3, 1 / RES, voxels.coords[:, 1:], voxels.feats,
                             torch.Size([*voxels.shape, *voxels.spatial_shape]))
    colours = (coloured.query_attrs(mesh.vertices)[:, :3].clamp(0, 1) * 255).byte().cpu().numpy()
    vertices = mesh.vertices.cpu().numpy().astype(np.float64) / cube["scale"] + cube["center"]
    faces = mesh.faces.cpu().numpy()
    return dict(vertices=vertices, faces=faces, normals=trimesh.Trimesh(vertices, faces, process=False).vertex_normals,
                colours=colours, diameter=pdist(vertices[ConvexHull(vertices).vertices]).max())


@torch.no_grad()
def main(assets):
    DECODED.mkdir(parents=True, exist_ok=True)
    shape_decoder = models.from_pretrained(CKPTS + "shape_dec_next_dc_f16c32_fp16").eval().cuda()
    shape_decoder.set_resolution(RES)
    colour_decoder = models.from_pretrained(CKPTS + "tex_dec_next_dc_f16c32_fp16").eval().cuda()
    for asset in assets:
        start = time.time()
        unfinished = DECODED / f".{asset}.npz"
        with open(unfinished, "wb") as f:
            np.savez(f, **decoded(shape_decoder, colour_decoder, np.load(CUBES / f"{asset}.npz")))
        unfinished.rename(DECODED / f"{asset}.npz")
        torch.cuda.empty_cache()
        print(asset, f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
