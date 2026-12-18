# stage 3's training targets: each object's true mesh as its TRELLIS.2 cube (shape and colour latents), by TRELLIS.2's data_toolkit path (dual_grid + encode_shape_latent, voxelize_pbr + encode_pbr_latent)
import sys
from collections import deque
import time
from multiprocessing import get_context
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


def dual_grid(vertices, faces):
    indices, dual, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
        torch.from_numpy(vertices).float(), torch.from_numpy(faces).long(), grid_size=RES, aabb=BOX,
        face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2)
    dual = dual * RES - indices
    assert torch.all(dual >= -1e-3) and torch.all(dual <= 1 + 1e-3)
    return indices, (torch.clamp(dual, 0, 1) * 255).type(torch.uint8), intersected.bool()


def pbr_voxels(vertices, faces, asset):
    corner_uv, image = texture(asset, str(GSO))
    assert len(corner_uv) == len(faces), asset
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(image), metallicFactor=0.0, roughnessFactor=0.5)
    mesh = trimesh.Trimesh(vertices[faces].reshape(-1, 3), np.arange(3 * len(faces)).reshape(-1, 3), process=False,
                           visual=trimesh.visual.TextureVisuals(uv=corner_uv.reshape(-1, 2), material=material))
    coords, attr = o_voxel.convert.textured_mesh_to_volumetric_attr(mesh, grid_size=RES, aabb=BOX)
    return coords, torch.cat([attr[k] for k in PBR], -1)


def voxelised(asset):
    start = time.time()
    torch.set_num_threads(1)
    mesh = np.load(COLOURED / f"{asset}.npz")
    vertices, center, scale = normalised(mesh["vertices"])
    return asset, center, scale, dual_grid(vertices, mesh["faces"]), pbr_voxels(vertices, mesh["faces"], asset), start


def encoded(encoder, *inputs):
    z = encoder(*inputs)
    return in_order(z.coords[:, 1:].cpu().numpy(), z.feats.float().cpu().numpy())


def in_order(coords, feats):
    order = np.lexsort(coords.T[::-1])
    return coords[order], feats[order]


def at_most_ahead(pool, assets, ahead):
    waiting = deque()
    for asset in assets:
        waiting.append(pool.apply_async(voxelised, (asset,)))
        if len(waiting) == ahead:
            yield waiting.popleft().get()
    while waiting:
        yield waiting.popleft().get()


@torch.no_grad()
def main(assets, workers=6):
    CUBES.mkdir(parents=True, exist_ok=True)
    too_big = (CUBES / "too_big.txt").read_text().split()[::2] if (CUBES / "too_big.txt").exists() else []
    todo = [a for a in assets if not (CUBES / f"{a}.npz").exists() and a not in too_big]
    shape_encoder = models.from_pretrained(CKPTS + "shape_enc_next_dc_f16c32_fp16").eval().cuda()
    colour_encoder = models.from_pretrained(CKPTS + "tex_enc_next_dc_f16c32_fp16").eval().cuda()
    pool = get_context("spawn").Pool(workers, maxtasksperchild=20)
    for asset, center, scale, (indices, dual, intersected), (pbr_coords, pbr), start in at_most_ahead(pool, todo, 2 * workers):
        try:
            coords, shape = encoded(shape_encoder, sparse(dual / 255.0, indices), sparse(intersected, indices))
            colour_coords, colour = encoded(colour_encoder, sparse(pbr / 255.0 * 2 - 1, pbr_coords))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            with open(CUBES / "too_big.txt", "a") as f:
                print(asset, len(indices), file=f)
            print(asset, len(indices), "cells at 1024: out of GPU memory, listed in too_big.txt", flush=True)
            continue
        assert np.array_equal(coords, colour_coords), f"{asset}: {len(coords)} shape cells, {len(colour_coords)} colour cells"
        unfinished = CUBES / f".{asset}.npz"
        with open(unfinished, "wb") as f:
            np.savez_compressed(f, coords=coords.astype(np.uint8), shape=shape, colour=colour, center=center, scale=scale)
        unfinished.rename(CUBES / f"{asset}.npz")
        torch.cuda.empty_cache()
        print(asset, len(coords), f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(p.stem for p in COLOURED.glob("*.npz")))
