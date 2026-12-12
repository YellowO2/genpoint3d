import argparse
from pathlib import Path

import numpy as np
import nvdiffrast.torch as dr
import torch
from estimater import PoseRefinePredictor, bilateral_filter_depth, compute_mesh_diameter, depth2xyzmap_batch, erode_depth, make_mesh_tensors
from scipy.spatial.transform import Rotation

from genpoint3d.shape.evaluate.foundationpose.tune import VAL_SAMPLES, Bodies, batch, update
from genpoint3d.shape.evaluate.released import depth_of

SHRINK = 10.0


def errors(true, poses):
    turn = Rotation.from_matrix(poses[:, :3, :3] @ true[:, :3, :3].transpose(0, 2, 1)).magnitude()
    move = poses[:, :3, 3] - true[:, :3, 3]
    return np.stack([np.degrees(turn), 100 * np.linalg.norm(move[:, :2], axis=1), 100 * np.abs(move[:, 2])], 1)


def ours(bodies, refiner, glctx, drawn, dtype):
    rendered, real, wanted_move, wanted_turn, radius = batch(bodies, refiner, glctx, drawn)
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        output = refiner.model(rendered, real)
    move, turn = update(refiner, {k: v.float() for k, v in output.items()}, radius)
    left = (move - wanted_move).cpu().numpy()
    turned = (Rotation.from_rotvec(turn.double().cpu().numpy()).inv() * Rotation.from_rotvec(wanted_turn.double().cpu().numpy())).magnitude()
    return np.stack([np.degrees(turned), 100 * np.linalg.norm(left[:, :2], axis=1), 100 * np.abs(left[:, 2])], 1)


def theirs(bodies, refiner, glctx, item, iteration):
    name, k, t, turn, move = item
    saved = bodies.saved[name]
    centred, tensors, diameter, centre = bodies.prepared[name, k]
    true = saved["world_to_cam"][t] @ saved["pose"][t, k]
    true[:3, 3] += true[:3, :3] @ centre
    start = true.copy()
    start[:3, :3], start[:3, 3] = turn @ true[:3, :3], true[:3, 3] + move
    K = saved["intrinsics"]
    depth = torch.as_tensor(depth_of(saved, t), device="cuda", dtype=torch.float)
    depth = bilateral_filter_depth(erode_depth(depth, radius=2, device="cuda"), radius=2, device="cuda")
    xyz = depth2xyzmap_batch(depth[None], torch.as_tensor(K, device="cuda", dtype=torch.float)[None], zfar=np.inf)[0]
    pose, _ = refiner.predict(rgb=np.asarray(saved["frames"][t]), depth=depth, K=K, ob_in_cams=start[None], xyz_map=xyz, mesh=centred,
                              mesh_tensors=tensors, glctx=glctx, mesh_diameter=diameter, iteration=iteration)
    return true, pose[0].cpu().numpy()


def shrunk(bodies, scale, drawn):
    for saved in bodies.saved.values():
        saved["depth"] = np.asarray(saved["depth"]) / scale
        saved["world_to_cam"][:, :3, 3] /= scale
        saved["pose"][..., :3, 3] /= scale
    for key, (centred, _, _, centre) in bodies.prepared.items():
        centred.vertices = centred.vertices / scale
        bodies.prepared[key] = (centred, make_mesh_tensors(centred), compute_mesh_diameter(model_pts=centred.vertices, n_sample=10000), centre / scale)
    return [(name, k, t, turn, move / scale) for name, k, t, turn, move in drawn]


def rows(bodies, refiner, glctx, drawn, unit):
    true = np.stack([theirs(bodies, refiner, glctx, d, 1)[0] for d in drawn])
    starts = np.stack([np.eye(4) for _ in drawn])
    for i, (name, k, t, turn, move) in enumerate(drawn):
        starts[i][:3, :3], starts[i][:3, 3] = turn @ true[i][:3, :3], true[i][:3, 3] + move
    in_metres = np.array([1, unit, unit])
    print("start", (np.median(errors(true, starts), 0) * in_metres).round(2), flush=True)
    for label, dtype in (("ours bf16", torch.bfloat16), ("ours fp16", torch.float16)):
        each = np.concatenate([ours(bodies, refiner, glctx, drawn[a:a + 16], dtype) for a in range(0, len(drawn), 16)])
        print(label, (np.median(each, 0) * in_metres).round(2), flush=True)
    for iteration in (1, 2):
        poses = np.stack([theirs(bodies, refiner, glctx, d, iteration)[1] for d in drawn])
        print(f"predict iteration {iteration}", (np.median(errors(true, poses), 0) * in_metres).round(2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val", nargs="+", type=Path, required=True)
    p.add_argument("--gso", required=True)
    args, _ = p.parse_known_args()
    refiner, glctx = PoseRefinePredictor(), dr.RasterizeCudaContext()
    torch.set_default_tensor_type("torch.cuda.FloatTensor")
    bodies = Bodies(args.val, args.gso, None)
    drawn = bodies.draw(np.random.default_rng(0), VAL_SAMPLES)
    print("median turn deg, move xy cm, move z cm (in the true scene's cm)", flush=True)
    rows(bodies, refiner, glctx, drawn, 1)
    print(f"scene shrunk {SHRINK}x: depth, camera and body translations, meshes", flush=True)
    rows(bodies, refiner, glctx, shrunk(bodies, SHRINK, drawn), SHRINK)


if __name__ == "__main__":
    main()
