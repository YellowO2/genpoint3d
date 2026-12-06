"""
Verification for step 1 (`genpoint3d/prepare/transform.py`).

Three checks, each of which fails loudly if the geometry is wrong:

  1. static scene    -- unprojected geometry agrees across frames despite the
                        camera moving. This is the real test of the reframing.
  2. reprojection    -- projecting the 3D trajectory back into each frame
                        reproduces the dataset's own 2D pixel coordinates
  3. fine projection -- the matrix the relative finder projects with puts the
                        ground-truth tracks on the dataset's 2D pixels

Run:  python scripts/check_transform.py [data_root]
"""

import sys

import torch

from genpoint3d.prepare.KubricSequenceDataset import KubricSequenceDataset
from genpoint3d.prepare.tools.geometry import batch_unproject
from genpoint3d.prepare.transform import transform
from genpoint3d.harness.score import transform
from genpoint3d.train.tools.camera import image_projection, project, to_pixels

PASS, FAIL = "  PASS", "  FAIL"


def report(name: str, ok: bool, detail: str) -> bool:
    print(f"{PASS if ok else FAIL}  {name:<22} {detail}")
    return ok


def check_static_scene(inputs) -> bool:
    pts = batch_unproject(inputs.depths, inputs.intrinsics, inputs.extrinsics)
    drift = (pts - pts[:1]).norm(dim=1)
    worst = drift.flatten(1).median(dim=1).values.max().item()
    extent = (pts[0].flatten(1).max(dim=1).values - pts[0].flatten(1).min(dim=1).values).norm().item()
    rel = worst / max(extent, 1e-6)
    return report("static scene", rel < 0.02,
                  f"median drift {worst:.4f} m = {100 * rel:.2f}% of scene extent {extent:.2f} m")


def check_reprojection(inputs, sample) -> bool:
    uv = to_pixels(transform(inputs.traj, inputs.extrinsics), inputs.intrinsics)
    err = (uv - torch.from_numpy(sample.coords_2d).float()).norm(dim=-1)[inputs.visibility]
    med = err.median().item()
    return report("reprojection", med < 1.0, f"median error {med:.3f} px over {inputs.visibility.sum()} visible samples")


def check_fine_projection(inputs, sample) -> bool:
    H, W = inputs.frames.shape[1:3]
    proj = image_projection(inputs.intrinsics[None], inputs.extrinsics[None], torch.tensor([[H, W]]),
                            torch.ones(1), torch.zeros(1, 3))
    uv, _ = project(inputs.traj[None], proj)
    err = (uv[0] * torch.tensor([W, H]) - torch.from_numpy(sample.coords_2d).float()).norm(dim=-1)[inputs.visibility]
    return report("fine projection", err.max().item() < 0.05,
                  f"worst error {err.max():.4f} px, median {err.median():.4f} px"
                  f" over {inputs.visibility.sum()} visible samples")


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "local/data/kubric_test"
    ds = KubricSequenceDataset(root, num_query_points=256)
    print(f"{len(ds)} sequence(s) in {root}\n")
    all_ok = True
    for i in range(len(ds)):
        sample = ds[i]
        inputs = transform(sample)
        print(f"[{sample.seq_id}]  T={sample.frames.shape[0]}  N={sample.traj_3d.shape[1]}")
        all_ok &= check_static_scene(inputs)
        all_ok &= check_reprojection(inputs, sample)
        all_ok &= check_fine_projection(inputs, sample)
        print()
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
