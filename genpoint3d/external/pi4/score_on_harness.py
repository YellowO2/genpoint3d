import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pi4 import Pi4
from pi4.models.layers import feature_pyramid, patch_positions

from genpoint3d.data.clips import MODES, is_tapvid3d, keep_settings, settings_of, split, stream
from genpoint3d.evaluate.score import score, summary, table, transform
from genpoint3d.model.fourd.fit import rigid_tracks

VISIBLE = 0.5
VARIANTS = ("raw", "raw_rigid", "true_depth", "true_depth_rigid")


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


@torch.inference_mode()
def pi4_motion(model, images):
    B, T, _, H, W = images.shape
    mean = images.new_tensor((0.485, 0.456, 0.406)).reshape(1, 1, 3, 1, 1)
    deviation = images.new_tensor((0.229, 0.224, 0.225)).reshape(1, 1, 3, 1, 1)
    normalized = (images - mean) / deviation
    positions = patch_positions(B * T, H // 16, W // 16, images.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens, initial = model.geometry_decoder(model.encoder(normalized.flatten(0, 1)), positions, B, T)
        return model.motion_decoder(initial, tokens, positions, B, T)[:, 5:]


@torch.inference_mode()
def pi4_flows(model, images, query_frames, motion=None):
    T = images.shape[1]
    motion = pi4_motion(model, images) if motion is None else motion
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = tracker_features(model.tracker, motion, images[0])
    for t in query_frames:
        order = (torch.arange(T) + t) % T
        restore = order.argsort()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tracks, visibility, _ = model.tracker.head(features[None, order])
        yield t, tracks[:, restore], visibility[:, restore].sigmoid()


def tracker_features(tracker, motion, frames):
    H, W = frames.shape[-2:]
    pyramid = torch.cat([tracker.motion_features(feature_pyramid(tracker.proj(m.float()), H, W, 4))[0] for m in motion.split(1)])
    rgb = tracker.rgb_encoder(frames)
    return torch.cat([tracker.head.fmap_conv(x) for x in torch.cat((pyramid.to(rgb.dtype), rgb), dim=1).split(1)])


@torch.inference_mode()
def pi4_tracks(model, images, query_frames):
    geometry = model(images)
    for t, tracks, visibility in pi4_flows(model, images, query_frames):
        yield t, geometry, tracks, model.lift_tracks(tracks, geometry["local_points"], geometry["camera_poses"],
                                             geometry["metric_scale"]), visibility


def pi4_prediction(model, clip, max_size):
    given = len(clip.frames)
    H0, W0 = clip.frames.shape[1:3]
    W, H = pi4_size(H0, W0, max_size)
    video = np.stack([np.asarray(Image.fromarray(f).resize((W, H), Image.Resampling.LANCZOS)) for f in clip.frames])
    images = torch.from_numpy(video).permute(0, 3, 1, 2).float().div(255).unsqueeze(0).cuda()
    px = torch.from_numpy(np.floor(clip.query_xy * [W / W0, H / H0]).astype(np.int64)).cuda()
    tracks = np.empty((given, len(clip.query_t), 3))
    xy = np.empty((given, len(clip.query_t), 2))
    probability = np.empty((given, len(clip.query_t)))
    for t, geometry, tracks_2d, tracks_3d, visibility in pi4_tracks(model, images, np.unique(clip.query_t).tolist()):
        cameras = metric_world_to_cam(geometry["camera_poses"][0].double().cpu().numpy(), geometry["metric_scale"][0].item())
        q = np.nonzero(clip.query_t == t)[0]
        u, v = px[q, 0], px[q, 1]
        tracks[:, q] = transform(tracks_3d[0][:, v, u].double().cpu().numpy(), cameras[0])
        probability[:, q] = visibility[0][:, v, u].float().cpu().numpy()
        xy[:, q] = (tracks_2d[0][:, v, u].double().cpu().numpy() + 0.5) * [W0 / W, H0 / H]
    probability *= np.isfinite(tracks).all(-1)
    return tracks, xy, probability, cameras


def true_lifted(xy, clip):
    H0, W0 = clip.frames.shape[1:3]
    inside = np.isfinite(xy).all(-1) & (xy >= 0).all(-1) & (xy < [W0, H0]).all(-1)
    px = np.where(inside[..., None], np.floor(np.nan_to_num(xy)), 0).astype(int)
    z = clip.depth[np.arange(len(xy))[:, None], px[..., 1], px[..., 0]]
    cam = np.concatenate([xy, np.ones(xy.shape[:-1] + (1,))], -1) @ np.linalg.inv(clip.intrinsics).T * z[..., None]
    to_first = clip.world_to_cam[0] @ np.linalg.inv(clip.world_to_cam[: len(xy)])
    first = np.einsum("tij,tnj->tni", to_first[:, :3, :3], cam) + to_first[:, None, :3, 3]
    return np.where(inside[..., None], first, np.nan)


def rigid_fit(tracks, probability, clip, truth):
    f = lambda x: torch.from_numpy(np.ascontiguousarray(x)).cuda()
    return rigid_tracks(f(tracks), f(probability), f(clip.query_t), f(truth.segment[truth.points])).cpu().numpy()


def padded(tracks, visible, length):
    extra = length - len(tracks)
    return (np.concatenate([tracks, np.repeat(tracks[-1:], extra, 0)]),
            np.concatenate([visible, np.zeros((extra, visible.shape[1]), bool)]))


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
        per = {v: [json.loads(f.read_text()) for f in sorted((args.out / v).glob("*.json"))] for v in VARIANTS}
        print({v: len(p) for v, p in per.items()}, "clips,", settings_of(args.out))
        print(table({f"Pi4 {v}": summary(p) for v, p in per.items() if p}))
        return
    model = Pi4.from_pretrained(args.weights).cuda()
    for v in VARIANTS:
        (args.out / v).mkdir(parents=True, exist_ok=True)
    keep_settings(args.out, f"Pi4 at max side {args.max_size}: raw with its own depth and camera, scored as estimated "
                            f"inputs; true_depth its 2D tracks lifted through the true depth and camera, scored as true "
                            f"inputs; _rigid with the rigid fit per body, masks given; {args.mode} mode, official {args.official}")
    paths = split(args.data, args.split)[: args.clips][args.shard :: args.shards]
    loaded = "estimated" if is_tapvid3d(paths[0]) else "true"
    for clip, truth in stream(paths, loaded, args.mode):
        tracks, xy, probability, cameras = pi4_prediction(model, clip, args.max_size)
        lifted = {"raw": (held(tracks), cameras, "estimated")}
        if loaded == "true":
            lifted["true_depth"] = (held(true_lifted(xy, clip)), clip.world_to_cam, "true")
        if truth.segment is not None:
            lifted |= {f"{v}_rigid": (rigid_fit(t, probability, clip, truth), c, setting) for v, (t, c, setting) in lifted.items()}
        for v, (fitted, given_cameras, setting) in lifted.items():
            pred, visible = padded(fitted, probability >= VISIBLE, clip.length)
            np.savez(args.out / v / f"{clip.name}.npz", tracks=pred, visible=visible, world_to_cam=given_cameras)
            s = score(pred, visible, given_cameras, truth, setting, args.official)
            (args.out / v / f"{clip.name}.json").write_text(json.dumps(s))
            print(clip.name, v, {k: round(x, 3) for k, x in s.items() if not k.endswith("_n")}, flush=True)


if __name__ == "__main__":
    main()
