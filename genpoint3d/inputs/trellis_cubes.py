# stage 3's training targets: each object's true mesh as its TRELLIS.2 cube (shape and colour latents), by TRELLIS.2's data_toolkit path (dual_grid + encode_shape_latent, voxelize_pbr + encode_pbr_latent)
import sys
import time
from pathlib import Path

import numpy as np
import o_voxel
import torch
import trimesh
from PIL import Image

import trellis2.models as models
import trellis2.modules.sparse as sp
from genpoint3d.inputs.surface import texture

GSO = Path.home() / "scratch" / "gso"
COLOURED = Path.home() / "scratch" / "cache" / "gso_coloured"
CUBES = Path.home() / "scratch" / "cache" / "gso_cubes"
CKPTS = "microsoft/TRELLIS.2-4B/ckpts/"
RES = 1024
BOX = [[-0.5] * 3, [0.5] * 3]
PBR = ["base_color", "metallic", "roughness", "alpha"]


def normalised(vertices):
    low, high = vertices.min(0), vertices.max(0)
    center = (low + high) / 2
    scale = 0.99999 / (high - low).max()
    return (vertices - center) * scale, center, scale


def sparse(feats, coords):
    coords = torch.as_tensor(coords).int()
    return sp.SparseTensor(feats.float(), torch.cat([torch.zeros_like(coords[:, :1]), coords], 1)).cuda()


def shape_cube(encoder, vertices, faces):
    indices, dual, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        torch.from_numpy(vertices).float(), torch.from_numpy(faces).long(), grid_size=RES, aabb=BOX,
        face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2)
    dual = dual * RES - indices
    assert torch.all(dual >= -1e-3) and torch.all(dual <= 1 + 1e-3)
    dual = (torch.clamp(dual, 0, 1) * 255).type(torch.uint8)
    z = encoder(sparse(dual / 255.0, indices), sparse(intersected.bool(), indices))
    return z.coords[:, 1:].cpu().numpy(), z.feats.float().cpu().numpy()


def colour_cube(encoder, vertices, faces, asset):
    corner_uv, image = texture(asset, str(GSO))
    assert len(corner_uv) == len(faces), asset
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(image), metallicFactor=0.0, roughnessFactor=0.5)
    mesh = trimesh.Trimesh(vertices[faces].reshape(-1, 3), np.arange(3 * len(faces)).reshape(-1, 3), process=False,
                           visual=trimesh.visual.TextureVisuals(uv=corner_uv.reshape(-1, 2), material=material))
    coords, attr = o_voxel.convert.textured_mesh_to_volumetric_attr(mesh, grid_size=RES, aabb=BOX)
    z = encoder(sparse(torch.cat([attr[k] for k in PBR], -1) / 255.0 * 2 - 1, coords))
    return z.coords[:, 1:].cpu().numpy(), z.feats.float().cpu().numpy()


def in_order(coords, feats):
    order = np.lexsort(coords.T[::-1])
    return coords[order], feats[order]


@torch.no_grad()
def main(assets):
    shape_encoder = models.from_pretrained(CKPTS + "shape_enc_next_dc_f16c32_fp16").eval().cuda()
    colour_encoder = models.from_pretrained(CKPTS + "tex_enc_next_dc_f16c32_fp16").eval().cuda()
    CUBES.mkdir(parents=True, exist_ok=True)
    for asset in assets:
        path = CUBES / f"{asset}.npz"
        if path.exists():
            continue
        start = time.time()
        mesh = np.load(COLOURED / f"{asset}.npz")
        vertices, center, scale = normalised(mesh["vertices"])
        coords, shape = in_order(*shape_cube(shape_encoder, vertices, mesh["faces"]))
        colour_coords, colour = in_order(*colour_cube(colour_encoder, vertices, mesh["faces"], asset))
        assert np.array_equal(coords, colour_coords), f"{asset}: {len(coords)} shape cells, {len(colour_coords)} colour cells"
        unfinished = CUBES / f".{asset}.npz"
        with open(unfinished, "wb") as f:
            np.savez_compressed(f, coords=coords.astype(np.uint8), shape=shape, colour=colour, center=center, scale=scale)
        unfinished.rename(path)
        torch.cuda.empty_cache()
        print(asset, len(coords), f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(p.stem for p in COLOURED.glob("*.npz")))
