# stage 3's training targets: each object's true mesh as its TRELLIS.2 cube (shape and colour latents) in a given box, by TRELLIS.2's data_toolkit path (dual_grid + encode_shape_latent, voxelize_pbr + encode_pbr_latent)
import sys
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

CACHE = Path.home() / "scratch" / "cache"
GSO = Path.home() / "scratch" / "gso"
COLOURED = CACHE / "gso_coloured"
CUBES = CACHE / "gso_cubes"
VOXELS = {"gso": CACHE / "gso_voxels", "objects": CACHE / "object_voxels"}
OUT = {"gso": CUBES, "objects": CACHE / "object_cubes"}
CKPTS = "microsoft/TRELLIS.2-4B/ckpts/"
RES = 1024
GRID = RES // 16
BOX = [[-0.5] * 3, [0.5] * 3]
PBR = ["base_color", "metallic", "roughness", "alpha"]


def gso_boxes():
    for path in sorted(COLOURED.glob("*.npz")):
        vertices = np.load(path)["vertices"]
        low, high = vertices.min(0), vertices.max(0)
        yield path.stem, path.stem, (low + high) / 2, np.eye(3), 0.99999 / (high - low).max()


def object_boxes():
    boxes = np.load(CACHE / "build_boxes.npz")
    yield from zip(boxes["name"], boxes["asset"], boxes["center"], boxes["rotation"], boxes["scale"])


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


def voxelised(row):
    kind, name, asset, center, rotation, scale = row
    start = time.time()
    torch.set_num_threads(1)
    mesh = np.load(COLOURED / f"{asset}.npz")
    vertices = (mesh["vertices"] - center) @ rotation * scale
    indices, dual, intersected = dual_grid(vertices, mesh["faces"])
    pbr_coords, pbr = pbr_voxels(vertices, mesh["faces"], asset)
    unfinished = VOXELS[kind] / f".{name}.npz"
    with open(unfinished, "wb") as f:
        np.savez(f, indices=indices.numpy(), dual=dual.numpy(), intersected=intersected.numpy(), pbr_coords=pbr_coords.numpy(),
                 pbr=pbr.numpy(), center=center, rotation=rotation, scale=scale)
    unfinished.rename(VOXELS[kind] / f"{name}.npz")
    return name, len(indices), time.time() - start


def voxelise(kind, workers):
    VOXELS[kind].mkdir(parents=True, exist_ok=True)
    boxes = gso_boxes() if kind == "gso" else object_boxes()
    todo = [(kind, *box) for box in boxes if not (VOXELS[kind] / f"{box[0]}.npz").exists() and not (OUT[kind] / f"{box[0]}.npz").exists()]
    with get_context("spawn").Pool(workers, maxtasksperchild=20) as pool:
        for name, cells, seconds in pool.imap_unordered(voxelised, todo):
            print(name, cells, f"{seconds:.1f}s", flush=True)


def encoded(encoder, *inputs):
    z = encoder(*inputs)
    return in_order(z.coords[:, 1:].cpu().numpy(), z.feats.float().cpu().numpy())


def in_order(coords, feats):
    order = np.lexsort(coords.T[::-1])
    return coords[order], feats[order]


@torch.no_grad()
def encode(kind):
    OUT[kind].mkdir(parents=True, exist_ok=True)
    shape_encoder = models.from_pretrained(CKPTS + "shape_enc_next_dc_f16c32_fp16").eval().cuda()
    colour_encoder = models.from_pretrained(CKPTS + "tex_enc_next_dc_f16c32_fp16").eval().cuda()
    for path in sorted(VOXELS[kind].glob("[!.]*.npz")):
        start = time.time()
        v = np.load(path)
        try:
            coords, shape = encoded(shape_encoder, sparse(torch.from_numpy(v["dual"]) / 255.0, v["indices"]), sparse(torch.from_numpy(v["intersected"]), v["indices"]))
            colour_coords, colour = encoded(colour_encoder, sparse(torch.from_numpy(v["pbr"]) / 255.0 * 2 - 1, v["pbr_coords"]))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            with open(OUT[kind] / "too_big.txt", "a") as f:
                print(path.stem, len(v["indices"]), file=f)
            print(path.stem, len(v["indices"]), "cells at 1024: out of GPU memory, listed in too_big.txt", flush=True)
            continue
        assert np.array_equal(coords, colour_coords), f"{path.stem}: {len(coords)} shape cells, {len(colour_coords)} colour cells"
        unfinished = OUT[kind] / f".{path.stem}.npz"
        with open(unfinished, "wb") as f:
            np.savez_compressed(f, coords=coords.astype(np.uint8), shape=shape, colour=colour, center=v["center"], rotation=v["rotation"], scale=v["scale"])
        unfinished.rename(OUT[kind] / f"{path.stem}.npz")
        path.unlink()
        torch.cuda.empty_cache()
        print(path.stem, len(coords), f"{time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    step, kind = sys.argv[1:3]
    voxelise(kind, int(sys.argv[3])) if step == "voxelise" else encode(kind)
