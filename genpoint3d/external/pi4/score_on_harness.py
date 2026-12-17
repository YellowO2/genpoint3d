import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from genpoint3d.data.clips import MODES, is_tapvid3d, keep_settings, settings_of, split, stream
from genpoint3d.evaluate.score import score, summary, table, transform

VISIBLE = 0.5


def pi4_size(height, width, max_size):
    s = max_size / max(height, width)
    return max(16, round(width * s / 16) * 16), max(16, round(height * s / 16) * 16)


def metric_world_to_cam(cam_to_world, metric_scale):
    pose = cam_to_world.copy()
    pose[:, :3, 3] *= metric_scale
    return np.linalg.inv(pose)


def held(tracks):
    T = len(tracks)
    valid = np.isfinite(tracks).all(-1)
    if not valid.any(0).all():
        raise ValueError(f"{(~valid.any(0)).sum()} queries are outside the image in every frame")
    t = np.arange(T)[:, None]
    last = np.maximum.accumulate(np.where(valid, t, -1), 0)
    next_valid = np.minimum.accumulate(np.where(valid, t, T)[::-1], 0)[::-1]
    return np.take_along_axis(tracks, np.where(last >= 0, last, next_valid)[..., None], 0)


def pi4_prediction(model, clip, max_size):
    given = len(clip.frames)
    H0, W0 = clip.frames.shape[1:3]
    W, H = pi4_size(H0, W0, max_size)
    video = np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.Resampling.LANCZOS)) for f in clip.frames])
    images = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).cuda()
    px = torch.from_numpy(np.floor(clip.query_xy * [W / W0, H / H0]).astype(np.int64)).cuda()
    tracks = np.empty((given, len(clip.query_t), 3))
    visible = np.empty((given, len(clip.query_t)), bool)
    cameras = None
    for t in np.unique(clip.query_t):
        out = model(images, query_frame=int(t))
        w2c = metric_world_to_cam(out["camera_poses"][0].double().cpu().numpy(), out["metric_scale"][0].item())
        cameras = w2c if cameras is None else cameras
        q = np.nonzero(clip.query_t == t)[0]
        u, v = px[q, 0], px[q, 1]
        world = out["tracks_3d"][0][:, v, u].double().cpu().numpy()
        tracks[:, q] = transform(world, w2c[0])
        visible[:, q] = (out["visibility"][0][:, v, u].float().cpu().numpy() >= VISIBLE) & np.isfinite(world).all(-1)
    tracks = held(tracks)
    return (np.concatenate([tracks, np.repeat(tracks[-1:], clip.length - given, 0)]),
            np.concatenate([visible, np.zeros((clip.length - given, visible.shape[1]), bool)]), cameras)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--clips", type=int)
    p.add_argument("--mode", required=True, choices=MODES)
    p.add_argument("--official", action="store_true")
    p.add_argument("--split", default="val", choices=("val", "adt", "minival_adt", "minival_pstudio", "minival_drivetrack"))
    p.add_argument("--merge", action="store_true")
    p.add_argument("--weights", default="yyfz233/Pi4")
    p.add_argument("--max-size", type=int, default=512)
    args = p.parse_args()
    if args.merge:
        per = [json.loads(f.read_text()) for f in sorted(args.out.glob("*.json"))]
        print(len(per), "clips,", settings_of(args.out))
        print(table({"Pi4": summary(per)}))
        return
    from pi4 import Pi4

    model = Pi4.from_pretrained(args.weights).cuda()
    args.out.mkdir(parents=True, exist_ok=True)
    keep_settings(args.out, f"Pi4's own depth and camera at max side {args.max_size}, scored as estimated inputs, "
                            f"{args.mode} mode, official {args.official}")
    paths = split(args.data, args.split)[: args.clips][args.shard :: args.shards]
    loaded = "estimated" if is_tapvid3d(paths[0]) else "true"
    for clip, truth in stream(paths, loaded, args.mode):
        pred, visible, cameras = pi4_prediction(model, clip, args.max_size)
        np.savez(args.out / f"{clip.name}.npz", tracks=pred, visible=visible, world_to_cam=cameras)
        s = score(pred, visible, cameras, truth, "estimated", args.official)
        (args.out / f"{clip.name}.json").write_text(json.dumps(s))
        print(clip.name, {k: round(v, 3) for k, v in s.items() if not k.endswith("_n")}, flush=True)


if __name__ == "__main__":
    main()
