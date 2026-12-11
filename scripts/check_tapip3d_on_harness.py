import argparse
import json
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch

from genpoint3d.harness.clips import MODES, keep_settings, settings_of, split, stream
from genpoint3d.harness.score import INPUTS, score, summary, table


def tapip3d_prediction(model, tools, clip, device, num_iters, grid):
    inference, resize_depth_bilinear, filter_depth = tools
    given = len(clip.frames)
    H0, W0 = clip.frames.shape[1:3]
    res = model.image_size
    K = np.broadcast_to(clip.intrinsics, (given, 3, 3)).copy()
    K[:, 0, :] *= (res[1] - 1) / (W0 - 1)
    K[:, 1, :] *= (res[0] - 1) / (H0 - 1)
    video = np.stack([cv2.resize(f, (res[1], res[0]), interpolation=cv2.INTER_LINEAR) for f in clip.frames])
    depths = np.stack([filter_depth(resize_depth_bilinear(d, (res[1], res[0])), 0.08, 15, k) for d, k in zip(clip.depth, K)])
    to_cam = clip.world_to_cam[:given] @ np.linalg.inv(clip.world_to_cam[0])
    query = np.concatenate([clip.query_t[:, None], clip.query_xyz], axis=1)
    f = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        coords, visible = inference(model=model, video=f(video).permute(0, 3, 1, 2) / 255.0, depths=f(depths), intrinsics=f(K),
                              extrinsics=f(to_cam), query_point=f(query), num_iters=num_iters, grid_size=grid)
    coords = coords.float().reshape(given, -1, 3).cpu().numpy().astype(np.float64)
    visible = visible.reshape(given, -1).cpu().numpy()
    return (np.concatenate([coords, np.repeat(coords[-1:], clip.length - given, 0)]),
            np.concatenate([visible, np.zeros((clip.length - given, visible.shape[1]), bool)]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ref-repo", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--clips", type=int)
    p.add_argument("--input", required=True, choices=INPUTS)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--official", action="store_true")
    p.add_argument("--split", default="val", choices=("val", "adt", "minival_adt", "minival_pstudio", "minival_drivetrack"))
    p.add_argument("--merge", action="store_true")
    p.add_argument("--num-iters", type=int, default=6)
    p.add_argument("--support-grid", type=int, default=16)
    args = p.parse_args()
    if args.merge:
        per = [json.loads(f.read_text()) for f in sorted(args.out.glob("*.json"))]
        print(len(per), "clips,", settings_of(args.out))
        print(table({"TAPIP3D": summary(per)}))
        return
    ref = Path(args.ref_repo).resolve()
    os.chdir(ref)
    sys.path.insert(0, str(ref))
    sys.modules["sophuspy"] = types.ModuleType("sophuspy")
    from datasets.data_ops import _filter_one_depth
    from utils.inference_utils import inference, load_model, resize_depth_bilinear

    device = torch.device("cuda")
    model = load_model("checkpoints/tapip3d_final.pth").to(device)
    model.set_image_size(model.image_size)
    args.out.mkdir(parents=True, exist_ok=True)
    keep_settings(args.out, f"{args.input} inputs, {args.mode} mode, official {args.official}")
    paths = split(args.data, args.split)[: args.clips][args.shard :: args.shards]
    for clip, truth in stream(paths, args.input, args.mode):
        pred, visible = tapip3d_prediction(model, (inference, resize_depth_bilinear, _filter_one_depth), clip, device,
                                  args.num_iters, args.support_grid)
        np.savez(args.out / f"{clip.name}.npz", tracks=pred, visible=visible)
        s = score(pred, visible, clip.world_to_cam, truth, args.input, args.official)
        (args.out / f"{clip.name}.json").write_text(json.dumps(s))
        print(clip.name, {k: round(v, 3) for k, v in s.items() if not k.endswith("_n")}, flush=True)


if __name__ == "__main__":
    main()
