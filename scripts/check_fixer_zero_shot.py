import json
import os
import sys

os.environ.setdefault("TORCH_HOME", os.path.expanduser("~/scratch/torch_hub"))
import cv2
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree

from threeDFixer.datasets.utils import edge_mask_morph_gradient, process_instance_image, process_scene_image, transform_vertices
from threeDFixer.pipelines import ThreeDFixerPipeline

INPUTS = os.path.expanduser("~/scratch/shape_input")
MODEL = os.path.expanduser("~/scratch/3d_fixer/weights/3D-Fixer")
CASES = ("tracked_7_points", "single_view_true_depth", "single_view_depth_error", "fused_e_all_points_box")
OUT = os.path.join(INPUTS, "out")
STEPS, GRID, MESH_SAMPLES, SURFACE_KEPT = 25, 64, 50000, 100000
C2W = torch.tensor([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=torch.float32)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


class EmptyStructure(Exception):
    pass


def case_points(z, case):
    if case == "tracked_7_points":
        return z["tracked_points"], np.ones(len(z["tracked_points"]))
    if case == "single_view_true_depth":
        return z["single_true_points"], z["marks"]
    if case == "single_view_depth_error":
        return z["single_noisy_points"], z["marks"]
    return z["fused_points"], z["fused_marks"]


def voxels(points, ct, cs, ft, fs):
    q = ((points - ct) / cs - ft) / fs
    q = q[(np.abs(q) < 0.5).all(1)]
    idx = np.clip(np.floor((q + 0.5) * GRID).astype(int), 0, GRID - 1)
    grid = np.zeros((GRID,) * 3, bool)
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return binary_fill_holes(grid)


def chamfer(a, b):
    return 0.5 * (cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean())


def main():
    pipe = ThreeDFixerPipeline.from_pretrained(MODEL, compile=False)
    pipe.cuda()
    fine = {}
    original = pipe.sample_sparse_structure

    def keep_fine(*args, **kw):
        result = original(*args, **kw)
        fine[kw["stage"]] = result[0].detach().cpu().numpy()
        if kw["stage"] == "fine" and not len(fine["fine"]):
            raise EmptyStructure
        return result

    pipe.sample_sparse_structure = keep_fine
    params = {"steps": STEPS, "cfg_strength": 5.0, "cfg_interval": [0.5, 1.0], "rescale_t": 3.0}
    rng = np.random.default_rng(0)
    os.makedirs(OUT, exist_ok=True)
    results = []
    for name in sorted(f[:-4] for f in os.listdir(INPUTS) if f.endswith(".npz")):
        z = np.load(os.path.join(INPUTS, name + ".npz"))
        rgb = Image.fromarray(z["rgb"]).convert("RGB")
        inst = z["mask"].astype(np.uint8)
        K = torch.from_numpy(z["K"]).float()
        scene_img, scene_img_masked = process_scene_image(rgb, inst, 518)
        inst_img, inst_mask, ro, rd, rc, rt = process_instance_image(rgb, inst, inst.astype(np.float32), torch.from_numpy(z["depth"]).float(), K, C2W, 518)
        theirs = (ro + rd * rt[..., None]).numpy()
        mine = np.concatenate([z["true_cam"], np.ones((len(z["true_cam"]), 1))], 1)
        affine = np.linalg.lstsq(mine, theirs, rcond=None)[0]
        fit_error = np.abs(mine @ affine - theirs).max()
        if fit_error > 1e-4:
            raise ValueError(f"{name}: camera frame to 3D-Fixer frame fit error {fit_error}")
        ext = C2W.clone()
        ext[:3, 1:3] *= -1
        to_fixer = lambda p: np.concatenate([p, np.ones((len(p), 1))], 1) @ affine
        surface = to_fixer(z["surface_cam"])
        surface = surface[rng.choice(len(surface), min(SURFACE_KEPT, len(surface)), replace=False)]
        extent = float(z["true_extent"])
        for case in CASES:
            cam_points, marks = case_points(z, case)
            try:
                out, ct, cs, ft, fs = pipe.run(torch.cat([inst_img, inst_mask]).cuda(), scene_image_masked=scene_img_masked.cuda(), seed=42, extrinsics=ext.cuda(),
                                               intrinsics=K.cuda(), points=to_fixer(cam_points).astype(np.float32), points_mask=marks.astype(np.float32),
                                               sparse_structure_sampler_params=params, slat_sampler_params=params, formats=["mesh"])
            except EmptyStructure:
                row = {"body": name, "case": case, "empty": True, "chamfer_mm": None, "chamfer_share": None, "iou": 0.0, "extent_cm": extent * 100, "points": int(len(cam_points))}
                print(json.dumps(row), flush=True)
                results.append(row)
                continue
            mesh = out["mesh"][0]
            vertices = transform_vertices(mesh.vertices.detach().cpu().numpy(), ops=["scale", "translation", "scale", "translation"],
                                          params=[fs, ft[None], cs, ct[None]])
            sampled = trimesh.sample.sample_surface(trimesh.Trimesh(vertices, mesh.faces.detach().cpu().numpy()), MESH_SAMPLES, seed=0)[0]
            distance = chamfer(sampled, surface)
            mesh_grid = voxels(sampled, ct, cs, ft, fs)
            made = np.zeros((GRID,) * 3, bool)
            coords = fine["fine"][:, 1:]
            made[coords[:, 0], coords[:, 1], coords[:, 2]] = True
            made, true = binary_fill_holes(made), voxels(surface, ct, cs, ft, fs)
            from_mesh = float((mesh_grid & made).sum() / (mesh_grid | made).sum())
            to_cam = lambda p: (p - affine[3]) @ np.linalg.inv(affine[:3])
            np.savez(os.path.join(OUT, f"{name}__{case}.npz"), vertices=to_cam(vertices), faces=mesh.faces.detach().cpu().numpy(), surface_cam=z["surface_cam"],
                     input_points=cam_points, input_marks=marks, coords=coords)
            row = {"body": name, "case": case, "empty": False, "mesh_vs_coords_iou": from_mesh, "input_to_surface_mm": float(cKDTree(surface).query(to_fixer(cam_points))[0].mean() * 1000), "chamfer_mm": distance * 1000, "chamfer_share": distance / extent, "iou": float((made & true).sum() / (made | true).sum()),
                   "extent_cm": extent * 100, "points": int(len(cam_points))}
            print(json.dumps(row), flush=True)
            results.append(row)
    json.dump(results, open(os.path.join(INPUTS, "results.json"), "w"), indent=1)
    print("table: mean over bodies of chamfer mm, share of size, IoU (empty outputs count as IoU 0 and are left out of the chamfer), empty outputs, median share")
    for case in CASES:
        rows = [r for r in results if r["case"] == case]
        done = [r for r in rows if not r["empty"]]
        print(f"{case:28} {np.mean([r['chamfer_mm'] for r in done]):.2f} {np.mean([r['chamfer_share'] for r in done]):.3f} {np.mean([r['iou'] for r in rows]):.3f}   empty {len(rows) - len(done)} of {len(rows)}   median share {np.median([r['chamfer_share'] for r in done]):.3f}")


if __name__ == "__main__":
    main()
